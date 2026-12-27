# F3 | FITQ 2.0 prefill on Snapdragon X Plus

Preview measurements on the eight-core X Plus, Linux aarch64, Hexagon v73, 32 GiB LPDDR5x, 2 GiB CMA. The model was the local BF16-calibrated Qwen4-35B-A3B FITQ 2.0 3 bpw checkpoint. The active tensors occupied 3,375,860,858 fixed bytes and 12,079,595,520 expert bytes. All measurements used the installed v73 skeleton. No DSP binaries were installed or changed.

**The 200–450+ tok/s target was missed.** Using comparable storage reads in the resident strict ABBA repeat, throughput rose from 85.53 to 88.15 tok/s at 1,024 tokens (+3.06%) and from 77.77 to 93.87 tok/s at 4,096 tokens (+20.70%). Each candidate run matched all 24 CPU reference IDs, used 0 B cgroup swap and returned exactly the starting CMA page count after SIGTERM. The final server always runs strict prompt arithmetic, including for fast and turbo requests. Earlier experimental runs reached 136.51 and 130.05 tok/s with different BF16 bank admission. Those rates describe a discarded server configuration.

## Reproduction

Build the base (`57dc4979`) and the measured strict candidate (`331f28b8`) with Rust 1.100.1, the repo Oryon CPU flags, `CARGO_PROFILE_RELEASE_LTO=off`, `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8` and the external FastRPC headers. Use `cargo build --locked --release -p server --features flash-npu-device --bin oxe-server`. Use one local server at a time with the attended device enabled, `OXE_NPU_STRICT=1` and `OXE_BATCH_MAX_SEQS=1`.

```sh
oxe-server --engine fitq2 --model "$MODEL" --ctx-size 6144 --ubatch-size 2048 \
  --spec-type none --no-idle-reprefill --echo off --prompt-cache off \
  --host 127.0.0.1 --port "$PORT" --alias lab --fast-alias lab:fast \
  --turbo-alias lab:turbo --oxe-npu-prefill device
```

The timings below were collected before the server policy correction. Use the final branch for the alias regression check. Use full model verification at server start. The server selected eight prompt workers and seven decode workers. For streamed runs append `--streamed-experts --hot-experts-bytes 6442450944` (the 6 GiB admission limit). For the plain CPU reference replace `device` with `off`.

1. Take the contents of `git show 57dc4979:crates/server/src/workspace_sam.rs` including the final newline. SHA-256 is `7ba110c4671f66247bf49f8af0d03748bd4c43aa741f2f96acedaabf4487b93c`.
2. POST to `/tokenize` with `add_special=false`. The 17,609 integer IDs have SHA-256 `62112abf856696452c51841530359af0f222b91ae5d1ee540ccb06709ed3e141` using Python's default `json.dumps` serialization.
3. POST the first 1,024 IDs, then the first 4,096 IDs to `/completion` as integer prompts with model `lab`, `temperature=0`, `n_predict=12`, `return_tokens=true` and `cache_prompt=false`. Require no truncation, zero cached tokens, the expected prompt count and a cold resume. A cold prompt starts with empty model state. OS file cache was left alone. The two lengths share one process per run.
4. Use whole-prompt `timings.prompt_ms`, excluding startup, decode and tokenization. Send SIGTERM, wait for exit, then sample CMA again after one second. Every process ran under cgroup v2 with `MemorySwapMax=0`, `SendSIGKILL=no` and unlimited shutdown grace. MemoryMax was 15,800 MiB streamed and 18,700 MiB resident. Compare `memory.swap.peak` with zero and `/sys/kernel/mm/cma/reserved/available_pages` before launch and after exit. The host already had unrelated swap usage. Cgroup peak memory can exclude file cache charged to other groups.

## Initial controls

The first server run used the unchanged base with the maximum streamed hot cache. The resident control used a separate memory limit after checking the active tensor footprint. The table gives milliseconds and tokens/s.

| Base configuration | 1,024 ms | tok/s | 4,096 ms | tok/s |
|---|---:|---:|---:|---:|
| Streamed, host FQ6 = 1 | 29,444.88 | 34.78 | 59,161.59 | 69.23 |
| Streamed, host FQ6 = 0 | 21,049.75 | 48.65 | 83,448.49 | 49.08 |
| Resident, host FQ6 = 1 | 16,265.14 | 62.96 | 52,778.45 | 77.61 |

These single passes include first-touch variation. Compare like residency in the paired measurements below. The initial streamed CPU run was a correctness control only.

## Wide FQ6

An isolated release harness ran `Executor::Hybrid::dense` with actual layer 0 linear-attention and layer 3 self-attention matrices. Inputs were `((31*i + i/37) % 221) as f32 / 113.0 - 1.0` in flat index order with integer division. Each call included preparation, projection, synchronization and output. Each cell is median milliseconds after discarding the first of five calls, with 1,024 / 2,048 rows. For the probe only, the strict width threshold included both 4,096 × 2,048 outputs so both used the same scaling order on both processors. The base server threshold is 4,096 output columns.

| Projection | K × N | Host | HMX last quarter | HMX all |
|---|---|---:|---:|---:|
| in_proj_qkv | 2048 × 8192 | 25.85 / 52.61 | 40.05 / 78.88 | 155.03 / 306.69 |
| in_proj_z | 2048 × 4096 | 13.31 / 26.69 | 20.85 / 40.75 | 78.22 / 154.55 |
| out_proj | 4096 × 2048 | 15.41 / 43.61 | 19.50 / 41.19 | 72.96 / 140.56 |
| q_proj | 2048 × 8192 | 27.62 / 52.44 | 39.88 / 79.17 | 155.01 / 307.16 |
| o_proj | 4096 × 2048 | 14.31 / 28.52 | 19.59 / 38.76 | 71.20 / 140.75 |

A second ABBA probe measured a 1,024-column HMX suffix on the 8,192-column projections, leaving seven 128-column tiles per CPU worker. Each run used ten timed calls after one warmup, with the previously verified weights. The entries are per-run medians in ms. Output bit-pattern checksums matched between placements for each projection and row count.

| Projection | Rows | Host | Split | Split | Host |
|---|---:|---:|---:|---:|---:|
| in_proj_qkv | 1024 | 25.83 | 25.12 | 23.58 | 42.60 |
| q_proj | 1024 | 26.70 | 42.87 | 24.19 | 29.32 |
| in_proj_qkv | 2048 | 57.02 | 47.61 | 46.58 | 80.88 |
| q_proj | 2048 | 55.78 | 46.90 | 46.75 | 52.83 |

Only the full 2,048-row microbatch won consistently on both projections. Automatic placement is limited to that shape on an eight-worker team. Setting `OXE_FITQ_HOST_FQ6=1` forces host execution, `0` forces full HMX for wide projections, and `OXE_FITQ_SPLIT_FQ6=1` retains the quarter split with host execution enabled. The 2,048-column strict output projections retain their original CPU path.

### Half-width follow-up

A standalone strict probe changed only the diagnostic split fraction from one quarter to one half. It used the eight-worker team and the same layer matrices and inputs as above. The table shows the median of six calls after one warmup in ms, alongside the earlier host runs. Each of the six strict output checksums matched both host checksums. The probe used 0 B peak swap and returned 490,336 available CMA pages before and after.

| Projection | Rows | First host pass | Half on HMX | Last host pass |
|---|---:|---:|---:|---:|
| in_proj_qkv | 1024 | 25.83 | 78.42 | 42.60 |
| in_proj_qkv | 2048 | 57.02 | 155.00 | 80.88 |
| in_proj_z | 1024 | 13.59 | 40.18 | 25.28 |
| in_proj_z | 2048 | 26.97 | 78.59 | 46.96 |
| q_proj | 1024 | 26.70 | 78.42 | 29.32 |
| q_proj | 2048 | 55.78 | 154.90 | 52.83 |

The strict half split lost every comparison. The diagnostic stays at one quarter and the automatic split at one eighth for the qualified full microbatch. The 2,048-column output projections remained on the CPU.

A separate standalone QFloat prototype combined an ordered CPU prefix with a QFloat suffix in the spare weight mapping. This changed checksums on every split shape compared with full QFloat. The following ms are medians of eight calls after warmup at 1,024 / 2,048 rows. The Z projection was an unsplit control. Both runs used 0 B peak swap and returned all 490,336 available CMA pages. This prototype was discarded.

| Projection | Full QFloat | Half split |
|---|---:|---:|
| in_proj_qkv | 29.03 / 53.96 | 54.30 / 40.92 |
| in_proj_z | 14.08 / 26.89 | 13.81 / 26.63 |
| out_proj | 13.09 / 24.82 | 8.96 / 17.14 |
| q_proj | 27.06 / 52.81 | 15.89 / 31.53 |
| o_proj | 13.13 / 24.85 | 8.57 / 17.76 |

## What actually ran on the DSP

The existing FITQ2 DSP operation interprets flag 8 as nonzero `mid.relaxed`. This selects the smaller QFloat workspace. Strict keeps its history and refinement. No DSP source change was needed. With a measured 8,388,608-byte VTCM grant, four workers and K=2048, FF=512, the non-profiled device response reported the following high-water marks. Both [FQ6, FQ6, FQ6] and [FQ2.5, FQ2.5, FQ3.5] gave the same values. The depth follows the DSP scratch formula in `oxn_fitq_panels.h` and `oxn_moe_fitq.c`.

| Rows | Strict bytes | Strict panels | QFloat bytes | QFloat panels |
|---:|---:|---:|---:|---:|
| 64 | 4,071,424 | 1 | 925,696 | 1 |
| 128 | 7,798,784 | 2 | 1,507,328 | 2 |
| 192 | 7,798,784 | 2 | 1,507,328 | 2 |
| 256 | 7,798,784 | 2 | 2,670,592 | 4 |
| 512 | 7,798,784 | 2 | 4,997,120 | 8 |
| 1,024 | 7,798,784 | 2 | 4,997,120 | 8 |

`OXN_DEVICE_SESSIONS` selects one to four PDs. The default is two if admitted, otherwise one. A layer uses one PD and two independent input/weight banks. The producer prepares the next command directly in a mapped bank during the preceding synchronous dispatch. Only the owner changes HOLD, submits commands, scatters borrowed FP32 results and restores the dense PD. Secondary PDs use a single FITQ2 subcommand in the existing batch protocol. There is only one HMX resource. Changing PD per command cost about 1–3 ms in the first probe, so consecutive commands of a layer stay together. Unused tails of mapped weight slots hold the shared FQ6 streams. Each hit compares the current bytes, reloads any overwritten stream and refreshes metadata. Routed weights still need copying or transposing. A streamed direct read supplies the adjacent scales before validation. No extra pair of heap weight buffers is allocated.

A standalone device probe compared the two banks in AABBA order on four successive layers against a synchronous PD 0 reference of the same mode. It used 256 rows, K=2048, FF=512 and FQ6, mixed FQ2.5/FQ3.5, FQ3.5 and FQ6 triples. All 160 comparisons across 1–4 PDs and both modes produced identical finite FP32 bits. This checks scheduling equivalence within a mode. It does not imply QFloat and strict arithmetic agree.

| PDs | Layer 3 strict, µs | Layer 3 QFloat, µs |
|---:|---|---|
| 1 | 2424, 2390, 2387, 2402, 2436 | 1861, 1885, 1852, 1863, 1856 |
| 2 | 3495, 2388, 2387, 2374, 2399 | 3037, 1858, 1908, 1904, 1913 |
| 3 | 2412, 2410, 2376, 2406, 2449 | 1850, 1889, 1892, 1894, 1894 |
| 4 | 4698, 2457, 2454, 2425, 2407 | 3919, 1872, 1873, 1917, 1916 |

These are dispatch-only samples. Layer 3 returns to PD 0 with three sessions. All four probes and the workspace probe returned 490,336 of 524,288 pages available before and after each run and had 0 B peak cgroup swap.

The attended release checks passed with `--test-threads=1`. Use the `oxn` package with `--features device` and `--ignored` to select `live_pipelined_moe_matches_single_pd_per_mode` from the library, and `live_strict_panels`, `live_qfloat_panels`, `live_dense_parity`, `live_fitq_batch` and `live_moe_outputs` from `fitq_hmx`. The first attempt to run two device tests concurrently in one process tripped the FastRPC single-owner guard. The serial runs passed with 0 B swap and 490,336 pages before and after. The panel tests cover native and transposed streams and compare 65, 192, 511, 512 and 1,025 logical rows with single-panel calls. The four-PD test covers 193 rows and successive banks on every PD. Dense FQ6 K=2048, N=8192 QFloat normalized maximum errors were 3.128e-7 at M=1024 and 3.508e-7 at M=2048.

## Prompt boundary and correctness

The two CPU reference completions, in order, were

```text
1024  [21, 19, 11, 6676, 2997, 25, 11272, 30606, 3353, 8958, 1411, 9815]
4096  [64595, 11, 10333, 1174, 198, 309, 460, 26, 198, 285, 333, 198]
```

These checks measure greedy token agreement for these prompts. Cross-backend logits and general model accuracy were outside the token comparison. In particular a match on these prompts cannot qualify an approximate graph as strict.

PR #815 review identified a strictness violation in the experimental server wiring. Even explicit experimental flags must leave prompt arithmetic strict. The corrected server constructs only `Executor::Hybrid` for device prefill, irrespective of the request alias, Q8 attention or WY flags. It uses the same 64-stripe routing limit and the same `hybrid-r64` identity for new and restored prompts. The existing fast-decode taint boundary still applies. The exact MTP bank opt-in is unchanged.

### Final server alias regression

Two fresh resident servers used the release build after the fix. Both had `OXE_FITQ_Q8_ATTN=1`, `OXE_FITQ_PACK_HMX=1`, `OXE_QWEN4_PROFILE=1`, device prefill and two PDs. Each row below is one process with four sequential requests. Speculation and prompt caching were off. Every request reported a cold start, zero cached tokens and twelve output IDs. Each 4,096-token prompt comprised two 2,048-token chunks.

| `OXE_FITQ_WY` | Alias and prompt length in order | Strict hybrid chunks | CPU IDs matched | Cgroup peak bytes | Available CMA pages before → after | Swap peak | SIGTERM exit |
|---|---|---:|---:|---:|---|---:|---:|
| 1 | fast 1024, strict 1024, turbo 4096, strict 4096 | 6/6 | 48/48 | 9,344,118,784 | 490,336 → 490,336 | 0 B | 0 |
| 0 | turbo 1024, strict 1024, fast 1024, strict 1024 | 4/4 | 48/48 | 3,995,852,800 | 490,336 → 490,336 | 0 B | 0 |

The owner logged strict hybrid execution for every chunk. Neither server installed experimental BF16 banks. The first dispatched 914 fused MoE commands and the second 588. Concurrent builds and tests exclude these runs from throughput comparisons. The server regression test also checks that all three aliases retain the strict arithmetic and state keys and restore the same prompt under strict mode.

### Historical QFloat prototype

The following experiments used an earlier server build. The experiment enabled HybridQFloat at 2,048 columns for fast or turbo requests with `OXE_FITQ_Q8_ATTN=1` and either `OXE_FITQ_WY=1` for chunkwise recurrence or `0` for ordinary recurrence. The trials also used `OXE_FITQ_PACK_HMX=1`. Q8 attention ran only on the initial aligned batch. The final server has no switch for this graph. HybridQFloat remains available to standalone experiments.

In the first resident two-PD experiment, the BF16 trunk fit but the optional PLE bank did not. With caches off and WY enabled, successive requests in a single process were as follows. This was a tuning run before the final controls.

| Alias | Rows | Prompt ms | tok/s | Matching CPU IDs |
|---|---:|---:|---:|---:|
| fast | 1024 | 9812.86 | 104.35 | 12/12 |
| strict | 1024 | 14416.76 | 71.03 | 12/12 |
| turbo | 1024 | 8876.66 | 115.36 | 12/12 |
| strict | 1024 | 11900.87 | 86.04 | 12/12 |
| turbo | 4096 | 43400.82 | 94.38 | 12/12 |

The 4,096-token run spent 11,012 ms in GDN, 4,447 ms in attention, 2,275 ms in BF16, 9,980 ms in packed projections and 12,554 ms in experts according to the nested host timers. These are wall intervals with overlapped work. The second 2,048-row attention stage took 4,226 ms after the initial Q8 path. Over the five prompts the producer recorded 1,701 ms exposed and 1,264 ms concurrent with dispatch. SIGTERM exited 0, swap peak was 0 B and available CMA was 490,336 pages before and after.

### Historical prototype reuse check

With prompt caching enabled on the server and in the request, the prototype received 1,024 tokens on fast, strict, turbo and strict in that order. The resident run and a separate 6 GiB streamed run returned the following sequences. The streamed trial admitted both the BF16 trunk and the PLE bank. Builds were active during these correctness checks, so their times are excluded.

| Request | Source | Cached | Evaluated | Matching CPU IDs |
|---|---|---:|---:|---:|
| fast | cold | 0 | 1024 | 12/12 |
| strict | cold | 0 | 1024 | 12/12 |
| turbo | cold | 0 | 1024 | 12/12 |
| strict | RAM, earlier strict prefix | 1024 | 0 | 12/12 |

The experimental sessions declined parking. The server parked the 1,035-token strict session and restored only its 1,024 prompt tokens on return. An initial harness assertion expected a cold fourth prompt. After checking the logged strict park and resume, the cache-specific rerun required this exact hit and the two strict CPU matches. Both servers exited 0 on SIGTERM with 0 B swap and 490,336 pages before and after.

A second prototype resident run with the strict 64-stripe budget and the new prefix key reproduced all four cache counts and all 48 IDs. It exited 0 on SIGTERM, with 0 B peak swap and 490,336 CMA pages available before and after.

## Engineering checks

- Formatting, workspace Clippy on all targets with warnings denied, and feature-enabled Clippy for the server, qwen4exp and oxn passed.
- `cargo test -p oxn --features npu-device` exited 101 at feature resolution. The package defines `device`. With that feature 185 tests passed and 60 were ignored. The six selected physical tests above ran separately.
- `cargo test -p qwen4exp --features npu-prefill` passed 428 tests, 17 ignored. The feature-enabled server FITQ suite passed 12 tests including strict alias identity, checkpoint restoration and fast-decode isolation.
- `cargo test --locked -p gguf --test env_documented` passed both tests and `python3 -I tools/ci/scan_tree.py` reported no findings.

## Historical QFloat routing measurements

The prototype fixed the routed HMX budget at one M64 stripe per 32 first-chunk rows for an experimental prompt. The shared expert has separate capacity. Whole experts outside that budget run on CPU concurrently. Strict uses its own fixed budget, described below. The table uses two PDs and WY explicitly disabled. All six requests matched 12/12 CPU IDs, had cold prompt state and ran without a compiler during the timed requests. Both the initial capped pass and the uncapped control used turbo. The capped repeat used fast for the short prompt and turbo for the long one. Both aliases selected the same graph.

| Routed budget | PLE bank | 1,024 ms | tok/s | 4,096 ms | tok/s | Expert ms, 1,024 / 4,096 | Fused calls / experts / rows |
|---|---|---:|---:|---:|---:|---:|---|
| Capped | no | 9150.03 | 111.91 | 31495.58 | 130.05 | 1877 / 6291 | 389 / 853 / 592257 |
| Uncapped | no | 8044.91 | 127.29 | 33372.68 | 122.74 | 2841 / 12338 | 960 / 6224 / 1471935 |
| Capped repeat | yes | 7501.17 | 136.51 | 31799.21 | 128.81 | 1573 / 6692 | 389 / 848 / 591907 |

The first pass read roughly 2 GiB from storage during requests, the second about 146 MiB, and the last about 388 MiB, sampled from process I/O counters at 1.5 s intervals. First touch and optional PLE admission limit throughput comparisons. The expert interval shrank on both capped runs at both lengths. Keeping the cap reduced transfers and moved work into otherwise idle CPU slots. The separate WY and ordinary recurrence trials also had different placement or memory conditions. They do not establish a controlled WY speedup. The higher experimental rates remain below the 200–450+ tok/s goal.

### Excluded timing controls

The following trials were excluded from speed conclusions. Each entry gives tokens/s at 1,024 and 4,096. They all matched the CPU reference IDs.

- An early streamed two-PD prototype returned 30.13 and 72.99 before deferring scale reads to the pager and restoring the original strict 2,048-column output arithmetic.
- During separate builds, capped ordinary recurrence returned 80.06 and 69.23. The uncapped trial returned 47.44 and 37.74 without BF16 bank admission. The capped WY run returned 43.52 and 59.08 with the PLE bank. Other jobs occupied up to nearly all eight cores.
- The streamed and resident CPU references ran alongside build work. They agreed on both 12-ID sequences and served only as correctness controls.

Each of these controls, the initial base runs and the quiet experimental runs exited 0 on SIGTERM, with a 0 B cgroup swap peak and 490,336 CMA pages available before and after. No global swap claim is made.

## Strict scheduling control

The first resident ABBA kept the original unlimited routed placement in strict mode. A used the base server with host FQ6 enabled. B added two-PD mapped staging and automatic FQ6 placement with the same strict expert set. Each process ran the complete two-prompt protocol.

| Run | 1,024 ms | tok/s | 4,096 ms | tok/s | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|
| A1 | 12,263.527 | 83.50 | 52,367.323 | 78.22 | 3,262,992,384 |
| B1 | 12,560.916 | 81.52 | 52,683.760 | 77.75 | 4,223,193,088 |
| B2 | 12,370.595 | 82.78 | 52,193.944 | 78.48 | 2,433,884,160 |
| A2 | 11,802.984 | 86.76 | 55,186.024 | 74.22 | 2,401,447,936 |

The pooled base / candidate rates were 85.10 / 82.15 tok/s at 1,024 (−3.47%) and 76.17 / 78.11 at 4,096 (+2.55%). Each candidate pass sent 1,471,846 logical rows in 958 commands. B1 recorded 1,052 ms of exposed staging and 521 ms concurrent with dispatch. B2 recorded 1,015 and 552 ms. The two 4,096-token expert intervals were 14,856 and 14,909 ms. This motivated testing a fixed placement budget in strict mode too. All four runs matched both CPU completions, returned 490,336 CMA pages available before and after, recorded 0 B peak swap and exited 0 after SIGTERM. The monitor sampled no compilers during prompts.

## Final strict placement

Qwen now sets a fixed upper bound of 64 routed M64 stripes per layer on the strict hybrid path, independent of the first batch length. The shared expert is additional. Every remaining route executes on the CPU. No route is dropped or reweighted. Both sides retain strict kernels. The new `hybrid-r64` identity separates this placement from older uncapped prefix and snapshot keys. The limit is set on reset, including before loading a saved state.

### First resident strict ABBA

A is the unchanged base with host FQ6 enabled. B is the candidate with automatic FQ6 placement and two PDs. Each row used a fresh process, without competing benchmark jobs. Times are whole-prompt milliseconds. Peak is the cgroup charge in bytes.

| Run | 1,024 ms | tok/s | 4,096 ms | tok/s | Peak bytes | CMA pages before → after | Swap peak | SIGTERM |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| A1 | 23,288.986 | 43.97 | 53,328.714 | 76.81 | 7,981,162,496 | 490,336 → 490,336 | 0 B | 0 |
| B1 | 11,321.437 | 90.45 | 42,763.534 | 95.78 | 2,660,155,392 | 490,336 → 490,336 | 0 B | 0 |
| B2 | 11,415.751 | 89.70 | 43,266.140 | 94.67 | 2,645,819,392 | 490,336 → 490,336 | 0 B | 0 |
| A2 | 11,992.089 | 85.39 | 53,472.828 | 76.60 | 2,407,141,376 | 490,336 → 490,336 | 0 B | 0 |

Throughput is total tokens divided by total prompt seconds for the two passes per build.

| Prompt | Base tok/s | Candidate tok/s | Change |
|---:|---:|---:|---:|
| 1,024 | 58.05 | 90.07 | +55.17% |
| 4,096 | 76.70 | 95.22 | +24.15% |

B1 recorded 486 ms of exposed staging and 291 ms concurrent with device work across both prompts.
B2 recorded 441 ms of exposed staging and 311 ms concurrent with device work across both prompts.

Both B runs dispatched 457 fused commands covering 1,265 expert instances and 660,390 logical rows over the two prompts. The 4,096-token expert intervals were 6,040 and 6,057 ms. The monitor sampled no compiler processes during any timed prompt. The 1,024-token storage reads were approximately 1,498 / 53 / 51 / 50 MiB in order, measured from process read counters sampled every 1.5 seconds. The 4,096-token reads were 97 / 91 / 90 / 91 MiB. The opening base pass incurred substantial additional storage work. Do not interpret the +55.17% short-prompt result as an execution speedup.

### Repeat with comparable storage reads

A is the unchanged base with host FQ6 enabled. B is the candidate with automatic FQ6 placement and two PDs. Each row used a fresh process, without competing benchmark jobs. Times are whole-prompt milliseconds. Peak is the cgroup charge in bytes.

| Run | 1,024 ms | tok/s | 4,096 ms | tok/s | Peak bytes | CMA pages before → after | Swap peak | SIGTERM |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| A1 | 11,992.089 | 85.39 | 53,472.828 | 76.60 | 2,407,141,376 | 490,336 → 490,336 | 0 B | 0 |
| B1 | 11,005.145 | 93.05 | 43,588.539 | 93.97 | 2,635,718,656 | 490,336 → 490,336 | 0 B | 0 |
| B2 | 12,227.554 | 83.75 | 43,682.353 | 93.77 | 2,593,673,216 | 490,336 → 490,336 | 0 B | 0 |
| A2 | 11,952.339 | 85.67 | 51,865.610 | 78.97 | 2,406,227,968 | 490,336 → 490,336 | 0 B | 0 |

Throughput is total tokens divided by total prompt seconds for the two passes per build.

| Prompt | Base tok/s | Candidate tok/s | Change |
|---:|---:|---:|---:|
| 1,024 | 85.53 | 88.15 | +3.06% |
| 4,096 | 77.77 | 93.87 | +20.70% |

B1 recorded 457 ms of exposed staging and 311 ms concurrent with device work across both prompts.
B2 recorded 446 ms of exposed staging and 309 ms concurrent with device work across both prompts.

The repeat shares the previous closing A2 as its opening A1, followed by three new launches. Across the seven unique launches the order was A B B A B B A. Each 1,024-token request in the repeat read about 50–51 MiB from storage and each 4,096-token request read 90–91 MiB. No compiler activity was sampled during the timed prompts. The shorter requests show appreciable variation between the B runs. Both 4,096-token B runs beat both A runs. The strict candidate matched 24/24 CPU IDs per launch, 96/96 across four candidate launches, on two distinct prompts. Every candidate pass recorded the same 457 fused commands, 1,265 expert instances and 660,390 logical rows. No device fallback was observed.

The repeat B runs reported the following host times in ms across both microbatches of each 4,096-token prompt. Set `OXE_QWEN4_PROFILE=1` for the same breakdown. These timers exclude some surrounding graph and server work.

| Pass | GDN | Attention | BF16 | Packed | Experts | PLE | Head |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | 3107 | 5504 | 11461 | 15254 | 6014 | 170 | 12 |
| B2 | 3014 | 5818 | 11216 | 14009 | 5999 | 169 | 12 |

At 200 tok/s the entire 4,096-token prompt would need to finish within 20.48 s. Packed projections and BF16 alone occupied 26.72 and 25.23 s. Eliminating all remaining exposed MoE staging time would leave that bottleneck in place. The strict path retains the original BF16 arithmetic and attention. The server excludes the QFloat path.

## Streamed checks

With the same 6 GiB hot cache and 15,800 MiB cgroup limit as the initial streamed run, a single cold pass was slower at both lengths. The 1,024-token prompt took 37,766.92 ms (27.11 tok/s, initially 34.78). The 4,096-token prompt took 62,990.14 ms (65.03 tok/s, initially 69.23). Both matched all 12 CPU IDs. Cgroup peak was 10,621,833,216 bytes, swap peak was 0 B, SIGTERM exited 0 and available CMA was 490,336 pages before and after. These two streamed observations were separated by other runs and do not isolate a causal change.

The producer reported 15,130 ms exposed and 1,243 ms concurrent with dispatch over both prompts. Packed projections took 16,871 ms at 1,024 and 25,298 ms at 4,096. The sampling monitor saw about 13.4 and 21.2 GiB of reads over the two request windows including decode. Generating the 12 IDs took another 46.18 and 51.75 seconds respectively, excluded from prefill throughput. Use the resident comparison for this machine when memory allows. The streamed result warrants further investigation.

After the resident ABBA measurements, a follow-up refactored the setup of per-worker readers into a shared helper to accommodate concurrent CPU work on main. The reader change only affects streamed execution. A release rerun with the same streamed settings returned 45.25 tok/s at 1,024 (22,628.35 ms) and 60.97 tok/s at 4,096 (67,184.16 ms). Both cold requests matched 12/12 CPU IDs. The two-PD run reported 457 fused commands, 1,265 expert instances and 660,390 logical rows, with 10,142 ms exposed and 1,168 ms concurrent staging. Cgroup memory peaked at its 16,567,500,800-byte limit with no OOM or swap. SIGTERM exited 0 and the available CMA count was 490,336 pages before and after. The spread across streamed launches precludes a reliable short-prompt speedup claim. Both streamed candidate passes were slower than the original long-prompt control.
