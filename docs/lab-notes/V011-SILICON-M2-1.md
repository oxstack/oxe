# V011-SILICON-M2-1 · Apple M2 Linux

## Test setup

Base `f7bc2fe7e0cd95afa877874afd0528e1ab9697f6`. Apple M2, 16 GiB, Linux ARM64. The four Blizzard CPUs reported capacity 522 and MIDR part 0x032. The four Avalanche CPUs reported capacity 1024 and part 0x033. The server already selects the high-capacity team for decode, keeps verification there and admits the full team for wide prompts.

The checkpoint was Nanbeige4.3-3B Q6_K. Its GGUF contains a Q8_0 output head (3072 × 166144), seven Q8_0 QKV layers and one Q8_0 FFN down projection. The remaining large projections use Q6_K. The loader reported 3.58 GiB. A 2.5 GB/token estimate would misrepresent this workload. MiniCPM5 Q4_K_M alone occupied about 8.5 GiB on disk with about 6.5 GiB available on the system. It was excluded from resident testing.

Both CPU arms used the same release build with the repository ARM64 target, LTO off, 16 codegen units and debug info off. Each comparison runs A1, B1, B2, A2. Rates use the combined work divided by combined elapsed time within each arm. Tests ran under systemd with `MemorySwapMax=0` and no system swap. The die sensor was sampled at one-second intervals. Thermal throttling was active under sustained load. A single ABBA block cannot quantify run-to-run uncertainty.

## Hybrid prefill

The first trial assigned contiguous ranges in the static row helper using rounded cumulative CPU capacity in pinned worker order for at least 16 work units. Dense matrix projections already draw dynamic work tickets. Their schedule was unchanged. The experiment used `oxe prefill-bench` with CPUs 0–7, context 4608, two repetitions, profiling and state hashing. Each length had a full untimed warmup followed by four independent prefills with no reused prefix. A used mask 1021. B added an experimental bit 4096.

| Prompt | A1 tok/s | B1 | B2 | A2 | Change | First ID | Serialized state FNV64, all four |
|---|---:|---:|---:|---:|---:|---:|---|
| 1024 | 68.99 | 63.49 | 72.02 | 72.34 | −4.45% | 13 | `08fde86e17a80031` |
| 4096 | 49.36 | 48.48 | 49.56 | 48.83 | −0.16% | 152343 | `7279a2d735bce3cf` |

Static weighting was rejected. At 1024 tokens, attention norm and quantization wait rose from 0.210 to 0.477 worker-seconds over two runs. At 4096, the dominant tiled attention phase already spent just 4.986 of 522.732 worker-seconds waiting in A. P-cluster frequency dropped to 2208 MHz during the long run.

| Prompt | Arm | FFN gate/up | Down and residual | QKV | Attention | Output projection |
|---|---|---:|---:|---:|---:|---:|
| 1024 | A | 37.42% | 19.51% | 14.64% | 14.56% | 11.31% |
| 1024 | B | 37.28% | 19.46% | 14.67% | 14.54% | 11.21% |
| 4096 | A | 26.57% | 13.90% | 10.47% | 39.16% | 8.04% |
| 4096 | B | 26.57% | 13.87% | 10.43% | 39.30% | 8.03% |

Percentages include phase wait and work summed across workers. Process peak RSS was 3376 MiB at 1024 tokens and 3761 MiB at 4096. Die temperatures at start, maximum and finish were 69.0 / 95.3 / 95.1 °C and 57.5 / 97.6 / 94.4 °C respectively. Both scopes reported 0 B peak swap and zero OOM kills.

### Second trial · Dynamic Q6_K panels

A second build used bit 4096 to test the dominant dynamic queue separately. P-cores claimed 64 output columns and E-cores 32 from a common cursor for whole Q6_K projections of at least 64 prompt rows. A used uniform 64-column tickets. Both arms had the same experimental one-lane CPU dispatch and the same profiling, state checks and warmup schedule as the first trial.

| Prompt | A1 tok/s | B1 | B2 | A2 | Change | Scope peak MiB | Die °C start / max / end |
|---|---:|---:|---:|---:|---:|---:|---|
| 1024 | 66.47 | 65.94 | 72.19 | 70.38 | +0.82% | 3932.6 | 65.1 / 97.7 / 94.1 |
| 4096 | 49.74 | 48.56 | 48.35 | 48.90 | −1.75% | 4211.1 | 68.0 / 98.1 / 93.1 |

Both lengths reproduced the first trial's state hashes and first tokens on all four calls, with zero swap and zero OOM kills. FFN gate/up wait fell from 1.505 to 0.828 worker-seconds at 1K and from 5.671 to 3.686 at 4K. At 4K the time working in that phase rose from 348.264 to 355.838 worker-seconds. Neither scheduling experiment cleared both lengths. The existing CPU pools and queue remain unchanged.

## CPU decode and verification

Nanbeige loops over the same 22 weight blocks twice. This explains why the logical per-step traffic exceeds the resident weight footprint. The phase profiler counted 5824.34 MB per single step, or 43.6 GB/s at the observed mean. This is a plan estimate including repeated visits. No DRAM controller counters were used.

The first CPU candidate sent complete Q6_K eight-row groups at K 3072, 6144 and 10752 through the native Apple panel with shared high bits. A retained the standard Linux Wave 14 and Wave 12 dispatch. The differential build set `CXXFLAGS=-DKERNELS_SYS_REQUIRE_WIDE` to trap on unsupported Q4_K and Q6_K lane paths covered by that guard. The switch for B was enabled only for the M2.

The CLI used a 64-token batched prompt, eight warmup steps, 48 measured steps and CPUs 4–7. Server launches used the automatic pools, context 2048, no prompt cache, eight warmup tokens, then 48 measured greedy tokens on a 27-token Python prompt. DFlash2 Q4_K_M used depth five with four verification workers. The server's timed generation excludes the subsequent independent replay. Units are tokens/s.

| Workload | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| CLI plain | 7.488 | 6.969 | 7.449 | 5.980 | +8.29% |
| Server plain | 7.665 | 7.646 | 7.557 | 7.668 | -0.85% |
| Server DFlash2 | 14.173 | 14.295 | 14.233 | 14.283 | +0.25% |

The CLI result is sensitive to stalls in A2 (214.46 ms p90). Median rates in order were 7.521, 7.526, 7.521 and 7.480. Server plain regressed. The panel change alone failed the shipping gate.

All four CLI ID hashes matched. All eight 48-token server responses matched the same token IDs and position/token/top-1 FP32 receipt `d17973e3f4cee997ecd6335937057cd637807ba4f70dbc5b5868eec4b964044c`. All four speculative replays returned `exactness_verified=true` against fresh plain decoding. Each accepted 36 of 75 draft tokens. This check covers the emitted winner and its FP32 score.

The Avalanche PMU was read via inherited user-space perf events. Counts below cover the entire CLI process, including startup, prefill and warmup. No kernel cycles are included.

| Counter, billions | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Cycles | 75.67 | 75.99 | 75.94 | 76.05 |
| Instructions | 199.31 | 194.85 | 194.86 | 199.34 |

A separate four-core streaming screen used a synthetic packed 10752 × 3072 Q6_K matrix, six copies and six alternating forward/reverse sweeps. Wave 14 reached a median 44.84 GB/s. The Apple panel reached 44.71 GB/s. Streaming hints placed one to six records ahead reached 44.81, 44.83, 44.79, 44.71, 38.23 and 33.92 GB/s respectively. Removing hints reached 44.89 GB/s. Outputs were compared byte for byte. These microbenchmarks offered no compelling reason to change native assembly.

### Four-worker phase profile

`verify-bench` used B with a 64-token prompt, four timed runs at each width and greedy replay through a growing context. Median times cover a whole verification call. Phase columns are mean worker milliseconds, averaged across four workers. Wait is separate. At M=1 the attention phase includes the output projection. RMSNorm and activation quantization are inside the parent phases. No separate timings were collected for these operations. The target uses Q6_K and Q8_0. Q4_K is present in the draft. OXE2 was absent.

| M | Median ms | QKV | Attention | Output | FFN gate/up | Down | Head | Wait | MB/run |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 133.61 | 22.64 | 17.49 | 0.00 | 52.43 | 27.01 | 12.02 | 1.90 | 5824.34 |
| 2 | 149.73 | 25.96 | 2.97 | 15.66 | 53.27 | 27.30 | 22.13 | 2.20 | 5824.39 |
| 3 | 153.64 | 26.46 | 4.44 | 15.87 | 54.12 | 27.49 | 22.31 | 2.63 | 5824.44 |
| 4 | 156.33 | 26.87 | 5.41 | 16.05 | 54.94 | 27.58 | 22.31 | 2.96 | 5824.49 |
| 5 | 172.51 | 28.98 | 6.80 | 18.01 | 61.13 | 30.90 | 22.45 | 3.51 | 5824.53 |
| 6 | 183.24 | 30.45 | 7.94 | 19.31 | 65.68 | 32.90 | 22.53 | 3.79 | 5824.58 |
| 7 | 205.29 | 31.16 | 9.43 | 22.40 | 75.69 | 38.35 | 22.84 | 4.45 | 5824.63 |
| 8 | 218.31 | 34.90 | 10.35 | 23.74 | 80.22 | 40.36 | 22.79 | 4.63 | 5824.68 |

### CPU memory and thermal log

Scope MiB is peak memory charged to the cgroup. Previously cached file-backed pages can be charged elsewhere. In particular, the CLI had 3.02 GiB peak process RSS. The scope figure alone cannot establish model residency. The dec rows are CLI runs, plain and draft are server runs.

| Run | Scope MiB | Die °C start / max / end | Swap B | OOM kills |
|---|---:|---|---:|---:|
| decA1 | 81.9 | 59.9 / 79.1 / 79.1 | 0 | 0 |
| decB1 | 57.3 | 79.6 / 83.7 / 81.6 | 0 | 0 |
| decB2 | 56.9 | 81.6 / 87.6 / 82.9 | 0 | 0 |
| decA2 | 56.9 | 83.0 / 87.5 / 84.8 | 0 | 0 |
| profile | 84.7 | 84.8 / 92.0 / 89.2 | 0 | 0 |
| plainA1 | 3807.5 | 67.9 / 84.6 / 83.5 | 0 | 0 |
| plainB1 | 3834.7 | 83.7 / 88.5 / 83.8 | 0 | 0 |
| plainB2 | 3912.2 | 84.0 / 89.7 / 84.5 | 0 | 0 |
| plainA2 | 3939.5 | 84.5 / 89.7 / 85.1 | 0 | 0 |
| draftA1 | 4936.2 | 66.9 / 88.7 / 83.7 | 0 | 0 |
| draftB1 | 4402.4 | 83.7 / 92.0 / 84.7 | 0 | 0 |
| draftB2 | 4395.4 | 84.8 / 93.2 / 85.4 | 0 | 0 |
| draftA2 | 4402.4 | 85.3 / 92.7 / 86.5 | 0 | 0 |

## Vulkan packed target

The isolated resident graph used FP32 KV and FP32 prompt options, 64 prompt IDs starting at 1024 and 4,900,491,140 allocated bytes reported by the graph. The graph already batches layer commands, shares packed weight strips and uses subgroup arithmetic. Each process generated 16 single rows, truncated back to the prompt, warmed each width and timed 16 calls at M=1 or three at M=2–8. Each timed call starts at the same prefix. Units are **verified rows per second** for M>1 and single-step tokens/s for M=1. These measurements exclude draft generation and rejection.

Each width compared all 166144 FP32 values per row against consecutive single-row greedy calls, including the sign of zero. The 16-row oracle was finite and identical across all four runs (SHA-256 `cf22ac7499398d122c2c33a6d4cd21f7e0c9f71146a175bd499d6c203b8222a4`). This tests GPU repeatability and width parity. It does not establish CPU parity or qualify Vulkan as the Linux strict default.

### Trial 1 · Two output strips instead of four

| M | A1 | B1 | B2 | A2 | Change |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.23 | 9.35 | 9.34 | 9.22 | +1.32% |
| 2 | 15.52 | 11.22 | 11.21 | 15.59 | -27.90% |
| 3 | 9.71 | 9.63 | 9.64 | 9.74 | -0.95% |
| 4 | 22.31 | 14.88 | 14.81 | 22.44 | -33.66% |
| 5 | 9.82 | 9.71 | 9.66 | 9.82 | -1.36% |
| 6 | 15.65 | 10.97 | 10.98 | 15.75 | -30.11% |
| 7 | 9.84 | 9.72 | 9.73 | 9.87 | -1.32% |
| 8 | 22.24 | 13.98 | 13.97 | 22.35 | -37.31% |

Open through first prefill in seconds was 10.78, 10.96, 11.01, 10.14.

| Run | Scope MiB | Die °C start / max / end | Swap B | OOM kills |
|---|---:|---|---:|---:|
| gpua1 | 5683.9 | 67.0 / 89.1 / 87.7 | 0 | 0 |
| gpub1 | 6169.3 | 89.4 / 94.3 / 92.5 | 0 | 0 |
| gpub2 | 6258.5 | 92.5 / 96.6 / 93.8 | 0 | 0 |
| gpua2 | 5588.7 | 93.8 / 93.8 / 91.9 | 0 | 0 |

The two-strip trial was rejected for multi-row work. The M=1 improvement justified a separate test of a narrow single-row kernel.

### Trial 2 · Share weights across the full verification width

The baseline grouped rows by the largest power-of-two divisor up to four. A width of seven therefore reloaded weights seven times. The trial used a single group for each width up to eight in the packed greedy path, retaining four output strips and the existing arithmetic. Widths one, two and four had the same workgroup shape in both arms. For this trial the die cooled to 68 °C or below before each launch. The physical device reported Vulkan 1.4.363, vendor 0x10005, device 0x8112, subgroup width 32.

| M | A1 | B1 | B2 | A2 | Change |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.23 | 9.21 | 9.22 | 9.06 | +0.72% |
| 2 | 15.58 | 15.57 | 15.54 | 15.55 | -0.07% |
| 3 | 9.71 | 20.54 | 20.43 | 9.71 | +110.92% |
| 4 | 22.45 | 22.41 | 22.32 | 22.46 | -0.42% |
| 5 | 9.83 | 25.62 | 25.49 | 9.83 | +160.05% |
| 6 | 15.75 | 25.85 | 25.80 | 15.76 | +63.90% |
| 7 | 9.88 | 26.41 | 26.38 | 9.86 | +167.47% |
| 8 | 22.34 | 26.49 | 26.41 | 22.35 | +18.38% |

Open through first prefill in seconds was 9.46, 10.49, 9.83, 8.40.

| Run | Scope MiB | Die °C start / max / end | Swap B | OOM kills |
|---|---:|---|---:|---:|
| gfulla1 | 5219.6 | 65.4 / 87.7 / 87.7 | 0 | 0 |
| gfullc1 | 5743.4 | 67.7 / 84.7 / 83.6 | 0 | 0 |
| gfullc2 | 5817.8 | 65.6 / 83.7 / 82.9 | 0 | 0 |
| gfulla2 | 5515.6 | 65.6 / 86.7 / 86.7 | 0 | 0 |

### Final dispatch · Single-row decode and full-width verification

A used the baseline graph. B used two output strips at M=1 and the full group for M=3, 5, 6, 7 and 8. Both arms used identical group and strip counts at M=2 and 4. The dispatch is limited to packed Q6_K and Q8_0 greedy projections on the measured Linux Vulkan device with FP32 KV and prompt settings. It leaves the CPU default, cooperative prompt path and raw Q4_K shaders unchanged. Each process started below 68 °C.

| M | A1 | B1 | B2 | A2 | Change |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.13 | 9.35 | 9.35 | 9.22 | +1.97% |
| 2 | 15.17 | 15.55 | 15.53 | 15.55 | +1.15% |
| 3 | 9.67 | 20.51 | 20.05 | 9.72 | +109.16% |
| 4 | 22.44 | 22.37 | 22.30 | 22.40 | -0.38% |
| 5 | 9.80 | 25.57 | 25.48 | 9.82 | +160.24% |
| 6 | 15.74 | 25.88 | 25.83 | 15.73 | +64.36% |
| 7 | 9.87 | 26.47 | 26.38 | 9.87 | +167.72% |
| 8 | 22.31 | 26.50 | 26.17 | 22.35 | +17.93% |

Open through first prefill in seconds was 8.81, 8.79, 8.47, 8.86.

| Run | Scope MiB | Die °C start / max / end | Swap B | OOM kills |
|---|---:|---|---:|---:|
| gfinala1 | 4880.3 | 67.5 / 90.2 / 90.2 | 0 | 0 |
| gfinald1 | 5762.0 | 67.6 / 87.8 / 86.5 | 0 | 0 |
| gfinald2 | 5685.9 | 67.5 / 89.9 / 88.0 | 0 | 0 |
| gfinala2 | 5906.9 | 66.8 / 88.1 / 88.1 | 0 | 0 |

The final ABBA produced the same full-logit digest in all four processes as trial 1. Single-row decode reached 9.35 tok/s. The 26.47 rows/s at M=7 is verification throughput. No end-to-end speculative GPU speedup or cross-backend exactness is claimed. M=4 measured 0.38% lower with identical shader geometry. Startup still took several seconds.

To repeat the check, build the diagnostic below on both revisions, applying only the example change to the baseline. The original runs compiled the resident and SPIR-V modules directly against the release dependencies with an equivalent standalone driver. The diagnostic additionally checks the number of queue submissions and uses the available-memory guard. Set `MODEL` to the target GGUF. Use a fresh process per arm with the same cache state and cooling interval.

```sh
cargo build --locked --release -p model --features resident --example resident
systemd-run --user --scope -p MemorySwapMax=0 \
  target/release/examples/resident "$MODEL" packed-widths
```

A separate run of the checked-in example reproduced the digest, checked one submission per timed call and passed all widths. Startup through prefill was 11.28 s, M=1 reached 9.28 tok/s and M=7 reached 26.41 rows/s. Scope peak was 4832.6 MiB, die temperature was 61.1 / 79.1 / 78.1 °C and peak swap and OOM kills were zero.

## Validation

- The ABBA builds used Rust 1.99.1. Formatting and all-target Clippy with warnings denied passed with the CI toolchain, Rust 1.100.1, for `model` with `resident`, `oxe-gpu` with JIT and `kernels-sys`.
- Workspace library and binary unit tests passed with test opt-level 1. The separate JIT suite passed six tests, including SPIR-V validation. Both environment documentation tests passed.
- The native differential harness `crates/kernels-sys/tests/tsunami_p.sh` compared 153,019,584 bytes with assembly disabled and enabled, including Q6_K widths 3072, 6144 and 10752. All bytes matched. This validates the tested dispatch and arithmetic. It does not certify assembly coverage for every operation in the engine.
- The repository scanner `python3 -I tools/ci/scan_tree.py` reported zero findings. This checkout has no `scripts/tree-scan.sh`.
