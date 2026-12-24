# V0910-5X on Snapdragon X Elite

The release build at `a94a7c32` failed with E0502 under `flash-npu-device`. Both sides use the field-borrow fix in this PR. No tuning change qualified. The tables show rejected trials, not release benchmarks.

## Protocol

Linux AArch64, 12 Oryon cores, 32 GiB, Hexagon v73. Offline locked release builds, 16,384 context, 2,048 microbatch unless noted, one process per arm, fresh cache history per process, temperature zero, repeat penalty one, thinking disabled. All completed ABBA measurements are included. Each row reports tok/s in run order and the arithmetic means of the two A and two B observations. Variation was substantial. A gain on one row did not offset a regression elsewhere.

The 4K row measures 4,096 uncached prompt tokens with 16 output tokens. Other rows measure generation. Prose, code and edits generated 128, 160 and 192 tokens. Qwen4 input lengths were 45, 52 and 946. MiniCPM5 lengths were 34, 42 and 940. Warm edits reused the entire edit prompt. Other rows had zero cache hits. These are custom workloads, not direct repeats of published release prompts.

Prompts used the user role with `/apply-template`, then raw token arrays with `/completion`.

- Prose used “Explain how a modern operating system manages virtual memory, page tables and page faults. Give detailed practical examples.”
- Code used “Write a Rust implementation of a thread safe least recently used cache with generic keys and values, constant time lookup and insertion. Include detailed unit tests.”
- The source was `crates/server/src/workspace_sam.rs` at `5bc2afab`. The 4K prompt took the first 16,000 characters and retained the first 4,080 and last 16 template tokens. Edits used “Reproduce the Rust source below exactly, changing only the first comment. Output the code without explanation.” followed by a newline and the first 3,100 characters.

## Profile before tuning

Separate diagnostic requests used 499 Hz user-cycle sampling over the whole request, including prompt processing. Engine ms/call divides decode engine time by engine calls. The remaining columns are percentages of samples grouped by kernel symbol. The kernel groups span multiple operators and are not exclusive layer timings.

| Model | Mode | Task | Engine ms/call | Q8_0 run | Wide Q6 | Wide Q4 | W13 gate/up | CPM down | Barriers |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | strict | prose | 66.44 | 25.06 | 6.56 | 7.50 | 5.58 | — | 9.97 |
| Qwen4 | strict | code | 68.16 | 25.22 | 6.18 | 7.91 | 6.68 | — | 9.14 |
| Qwen4 | turbo | prose | 47.52 | 32.02 | 7.64 | 5.57 | 3.68 | — | 11.90 |
| Qwen4 | turbo | code | 49.19 | 33.16 | 7.78 | 3.59 | 4.31 | — | 15.24 |
| MiniCPM5 | strict | prose | 26.11 | 0.16 | 5.73 | 22.02 | 15.24 | 16.49 | 7.47 |
| MiniCPM5 | strict | code | 40.53 | 0.13 | 5.85 | 26.22 | 13.28 | 16.84 | 9.66 |
| MiniCPM5 | turbo | prose | 28.58 | 0.15 | 7.68 | 29.06 | 11.54 | 14.87 | 8.23 |
| MiniCPM5 | turbo | code | 32.18 | 0.13 | 6.68 | 28.67 | 12.83 | 16.00 | 7.13 |

On strict prose the DSpark profiler recorded 70 draft phase samples totaling 310.2 ms within 2,219.5 ms of engine time. Mean microseconds per sample were 355 injection, 8 embedding, 1,000 attention, 2,527 FFN, 515 head and top-64, and 27 Markov.

The MiniCPM5 turbo W4A8 trace covered 4,252.88 ms of prompt time at 963.11 tok/s with 4,347/4,347 hot slots. DSP span sums were 1,761.22 ms attention/output, 1,248.25 ms MoE, 371.08 ms QKV and 16.83 ms FFN down. Host spans included 691.55 ms gather/unpack, 300.93 ms routing and 165.43 ms pack/copy. RPC gaps summed to 38.65 ms. Spans overlap across lanes. Even removing all recorded gaps from wall time would yield only about 972 tok/s.

The samples do not establish per-width operator times, MTP drafting cost, DRAM bandwidth, or a zero fallback count. The default DSP library lacked W4A8 support. The W4A8 runs selected a local capable library through `ADSP_LIBRARY_PATH`. No DSP files were changed.

## Qwen4 with 8 versus 12 workers

Qwen4-35B-A3B UD-Q4_K_S with native MTP-5 and CPU prefill. Every timed arm and plain control reached 256/256 experts on 40/40 layers. Two earlier Hexagon probes admitted only 223 and 228 experts per layer. Those probes are excluded from resident comparisons. A used eight workers throughout. B used twelve.

| Mode | Workload | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| strict | 4K | 217.25 | 261.58 | 250.47 | 198.22 | 207.74 | 256.02 | 23.24% |
| strict | prose | 30.67 | 22.04 | 28.22 | 28.31 | 29.49 | 25.13 | -14.79% |
| strict | code | 38.75 | 36.48 | 36.74 | 39.04 | 38.90 | 36.61 | -5.88% |
| strict | cold | 97.77 | 86.85 | 88.49 | 91.18 | 94.47 | 87.67 | -7.20% |
| strict | warm | 125.94 | 133.69 | 118.34 | 123.25 | 124.60 | 126.01 | 1.14% |
| fast | 4K | 199.15 | 237.89 | 238.21 | 201.25 | 200.20 | 238.05 | 18.91% |
| fast | prose | 41.76 | 24.77 | 35.40 | 24.88 | 33.32 | 30.09 | -9.71% |
| fast | code | 40.97 | 40.96 | 21.79 | 47.97 | 44.47 | 31.38 | -29.45% |
| fast | cold | 101.79 | 120.14 | 95.96 | 101.14 | 101.47 | 108.05 | 6.49% |
| fast | warm | 121.26 | 129.74 | 127.64 | 118.96 | 120.11 | 128.69 | 7.14% |
| turbo | 4K | 205.45 | 239.17 | 240.95 | 200.44 | 202.94 | 240.06 | 18.29% |
| turbo | prose | 44.84 | 34.71 | 41.73 | 41.10 | 42.97 | 38.22 | -11.06% |
| turbo | code | 51.28 | 41.44 | 45.33 | 48.19 | 49.74 | 43.39 | -12.77% |
| turbo | cold | 127.80 | 111.39 | 108.86 | 121.98 | 124.89 | 110.13 | -11.82% |
| turbo | warm | 137.56 | 153.37 | 143.91 | 135.62 | 136.59 | 148.64 | 8.82% |

## Qwen4 with separate verification width

A used eight workers throughout. B used eight for decode and verification and twelve for CPU prefill. This experimental build separated the verification width from the batch width. It was discarded.

| Mode | Workload | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| strict | 4K | 217.65 | 259.59 | 252.79 | 206.98 | 212.31 | 256.19 | 20.67% |
| strict | prose | 30.89 | 30.08 | 30.72 | 30.81 | 30.85 | 30.40 | -1.44% |
| strict | code | 39.64 | 39.35 | 38.47 | 39.24 | 39.44 | 38.91 | -1.35% |
| strict | cold | 84.82 | 91.81 | 91.69 | 90.36 | 87.59 | 91.75 | 4.75% |
| strict | warm | 127.01 | 126.41 | 124.23 | 126.07 | 126.54 | 125.32 | -0.97% |
| fast | 4K | 198.20 | 219.18 | 216.94 | 188.96 | 193.58 | 218.06 | 12.64% |
| fast | prose | 41.33 | 39.89 | 30.73 | 33.87 | 37.60 | 35.31 | -6.08% |
| fast | code | 45.71 | 43.30 | 42.83 | 48.17 | 46.94 | 43.07 | -8.25% |
| fast | cold | 113.76 | 100.26 | 98.02 | 101.08 | 107.42 | 99.14 | -7.71% |
| fast | warm | 122.56 | 119.42 | 119.47 | 118.58 | 120.57 | 119.45 | -0.93% |
| turbo | 4K | 205.81 | 245.27 | 233.99 | 198.45 | 202.13 | 239.63 | 18.55% |
| turbo | prose | 35.47 | 39.20 | 43.01 | 40.66 | 38.07 | 41.10 | 7.98% |
| turbo | code | 45.68 | 40.46 | 45.63 | 49.06 | 47.37 | 43.05 | -9.13% |
| turbo | cold | 50.06 | 125.34 | 97.03 | 123.73 | 86.89 | 111.19 | 27.96% |
| turbo | warm | 101.91 | 133.28 | 132.92 | 133.04 | 117.48 | 133.10 | 13.30% |

## MiniCPM5 with DSpark

MiniCPM5-15B-A2.5B Q4_K_M and Q4_K DSpark depth seven. Decode used CPU prefill and 11 cores in order 11,1,5,9,2,6,10,3,7,8,4. A used static scheduling and B used 128-row dynamic tiles. Separate 4K servers tested the default MoE schedule against requesting `OXE_NPU_MOE_UNSPLIT=1`. Strict used W8. Fast and turbo used W4A8 MoE and HMX-only attention with tracing, in that order. The two modes therefore differ in startup state.

| Mode | Workload | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| strict | 4K | 669.25 | 609.99 | 682.18 | 657.59 | 663.42 | 646.09 | -2.61% |
| strict | prose | 42.86 | 61.89 | 60.80 | 47.09 | 44.97 | 61.34 | 36.40% |
| strict | code | 64.13 | 67.48 | 48.87 | 53.27 | 58.70 | 58.17 | -0.90% |
| strict | cold | 176.44 | 172.16 | 171.06 | 174.76 | 175.60 | 171.61 | -2.27% |
| strict | warm | 196.27 | 186.74 | 177.32 | 181.88 | 189.07 | 182.03 | -3.73% |
| fast | 4K | 901.46 | 881.37 | 925.17 | 913.62 | 907.54 | 903.27 | -0.47% |
| fast | prose | 70.49 | 68.06 | 66.75 | 68.63 | 69.56 | 67.41 | -3.09% |
| fast | code | 69.28 | 70.07 | 69.88 | 69.04 | 69.16 | 69.98 | 1.17% |
| fast | cold | 165.66 | 168.61 | 165.59 | 168.95 | 167.31 | 167.10 | -0.12% |
| fast | warm | 187.68 | 178.92 | 186.44 | 184.02 | 185.85 | 182.68 | -1.71% |
| turbo | 4K | 974.44 | 968.18 | 960.97 | 966.58 | 970.51 | 964.58 | -0.61% |
| turbo | prose | 72.26 | 48.87 | 68.58 | 67.58 | 69.92 | 58.73 | -16.01% |
| turbo | code | 74.26 | 71.23 | 53.61 | 74.61 | 74.44 | 62.42 | -16.14% |
| turbo | cold | 162.14 | 170.98 | 158.84 | 149.89 | 156.02 | 164.91 | 5.70% |
| turbo | warm | 177.57 | 180.53 | 182.19 | 182.59 | 180.08 | 181.36 | 0.71% |

## MiniCPM5 W4A8 microbatch trial

A requested 2,048 rows and B requested 4,096. The request size does not prove a different internal tile size.

| Mode | Workload | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fast | 4K | 899.24 | 925.65 | 880.00 | 817.38 | 858.31 | 902.82 | 5.19% |
| turbo | 4K | 966.55 | 967.99 | 955.08 | 970.95 | 968.75 | 961.53 | -0.75% |

## Controls and teardown

All 60 strict timed token arrays matched same-build plain greedy output, 40 for Qwen4 and 20 for MiniCPM5. Plain controls used the same prompt schedule and prefill backend. MiniCPM5 used the static plain control for both scheduling arms and the default W8 plain control for both strict prefill arms. Relaxed outputs were not parity gates.

All 36 server scopes ran with attended mode, 26 GiB memory limit and zero swap limit. Peak scope swap was 0 B. Peak scope memory across runs was 25,450,680,320 bytes. All servers exited with status zero after SIGTERM. Reserved CMA returned to 506,640 pages after each scope with zero allocation failures. Host-wide swap was already in use and increased during the study. The zero-swap result applies only to benchmark scopes.
