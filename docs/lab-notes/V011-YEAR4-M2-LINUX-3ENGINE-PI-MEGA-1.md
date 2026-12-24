# V011-YEAR4-M2-LINUX-3ENGINE-PI-MEGA-1

Experimental results on Apple M2, Linux aarch64, 16 GiB, Honeykrisp Vulkan 1.4. Qualification remains incomplete. Do not publish these results as release benchmarks.

The merge at `d09c0692ecbfa36c7f4e4a9b47b7695f521c7b50` combines `128666427c73ce2fd47db7bf27d6cf38a412201d` and `2d72bdccccc9e7746de10087922cd68885eef23f`. Implementation at `b0bad246f4b0c75882d49449ffe7c97716ab1fe1`, followed by the benchmark array chunk cleanup at `829dbbb6214c65c07ab2a99acc3091110dc874d0`. Rust 1.100.1, release, 16 codegen units, LTO and debug info disabled, Apple Forge build profile. Swap disabled. Timings below are physical measurements. Each ratio divides the sum of both A times by the sum of both B times.

## Numerical coverage

The M2 shader forms a dot product per four components before accumulating into one FP32 register per activation row. The absolute sum stays below 128 × 128 × 42, so the partial integers remain exactly representable. Scale accumulation retains its original order. A separate subgroup broadcast experiment took about 3 ms at M=8 under build load and was discarded.

The live GPU tests used `cargo test --release --locked -p oxe-gpu --features jit,hyperdrive --lib` with each test name and `-- --ignored --nocapture`. With `OXE_FORBID_FALLBACK=1`, direct Vulkan `fitq_model_shapes` matched ARM64 SDOT bitwise for 81,460,736 of 81,460,736 values across 20 K,N pairs and M=1 through 16. All 320 dispatch cases completed. The independent CPU test `fq35_verify_shapes` compared 6,336,512 values to scalar decoding on 11 shapes over the same M range, with zero mismatches and zero scalar fallbacks. The scalar and GPU shape sets differ. Direct Vulkan calls cannot establish production routing.

## Memory and submission audit

The resident Vulkan path caches descriptors by buffer pair. The FITQ plan allocates panels at the configured maximum shape and reuses them across active row counts. The separate Vulkan attention import tables track borrowed ranges by address and size, capped at 64 scratch and 256 KV entries. Merging overlapping borrowed ranges without proving their lifetimes would be unsafe. This review found no unbounded per-length arena in those paths. It does not establish flat process RSS.

The SPIR-V generator emits shader code. Submission in the resident and legacy paths uses blocking fence waits. No timer-based completion polling was found there. The measurements below use synchronous readback. No asynchronous host overlap is claimed.

## Final GPU and CPU repeat

The final implementation at `b58f078cac80fd3607fce47fbf83ae353fbeb833` shares one FITQ device across 112 independent plans in the serial stack benchmark. Each plan owns its buffers and fence. The Q6_K reference uses its own device. The M2 sixteen-row bucket uses two workgroups of eight rows. Shape validation uses checked multiplication. The build omits the duplicate M2 GEMV binary and the inventory tokenizer receives a JSON content type.

All 320 GPU cases passed again with 81,460,736 bitwise matches. All 475,136 microbenchmark outputs matched. Peak sampled temperatures were 68.027 °C in the GPU microbenchmark, 71.563 °C in the CPU repeat and 69.065 °C in the stack. Methodology and original results follow. The single-projection M=4 result varied across runs. M=8 and M=16 missed both thresholds.

| Benchmark and M | A1 | B1 | B2 | A2 | A/B |
|---|---:|---:|---:|---:|---:|
| GPU packed Q6_K 1 µs | 1075.34 | 852.24 | 795.52 | 821.78 | 1.151 |
| GPU packed Q6_K 4 µs | 1078.38 | 1109.90 | 1109.88 | 1110.77 | 0.986 |
| GPU packed Q6_K 8 µs | 1408.49 | 1521.86 | 1542.86 | 1399.98 | 0.916 |
| GPU packed Q6_K 16 µs | 1741.03 | 2504.88 | 2490.43 | 1732.36 | 0.695 |
| CPU Q4_K 4 µs | 840.66 | 1227.54 | 1220.59 | 837.34 | 0.685 |
| CPU Q4_K 8 µs | 1663.50 | 1727.28 | 1692.66 | 1695.91 | 0.982 |
| CPU Q6_K 4 µs | 1039.39 | 1228.32 | 1222.34 | 935.40 | 0.806 |
| CPU Q6_K 8 µs | 1884.62 | 1712.14 | 1668.35 | 1895.59 | 1.118 |
| Stack Q6_K 1 ms | 89.788 | 70.441 | 70.593 | 73.133 | 1.155 |
| Stack Q6_K 8 ms | 140.300 | 132.370 | 132.218 | 134.707 | 1.039 |

### Register and shared memory experiments

Four-row groups require additional decoding. Sharing decoded stripes between these groups via double-buffered workgroup memory added traffic. Neither variant was retained. The timing experiments cannot establish register spills without hardware counter evidence. Times in µs per projection.

| Variant and M | Packed Q6_K A1 | Fq3p5 B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Four rows 8 | 1414.61 | 1755.49 | 1768.14 | 1426.37 |
| Four rows 16 | 1754.42 | 3064.02 | 3085.04 | 1746.35 |
| Shared stripes 8 | 1417.45 | 3526.33 | 3540.11 | 1398.66 |
| Shared stripes 16 | 1755.97 | 5984.64 | 5975.18 | 1714.17 |
| Unrolled stripes 8 | 1421.67 | 1647.15 | 1650.93 | 1398.45 |
| Unrolled stripes 16 | 1754.07 | 3243.56 | 3252.78 | 1726.80 |
| Eight rows 8 | 1655.64 | 1525.28 | 1514.87 | 1403.02 |
| Eight rows 16 | 1757.84 | 2510.97 | 2506.03 | 1726.59 |
| Dual accumulators 8 | 1412.29 | 1462.23 | 1607.93 | 1315.11 |
| Dual accumulators 16 | 1753.04 | 2653.37 | 2661.66 | 1737.69 |

## Initial real-weight projection stack

The `mini_projection_stack` test uses 112 projections from 28 MiniCPM5-15B-A2.5B Q4_K_M layers, selecting experts 0–15 and the shared expert for sparse layers. The bundle generator used local ggml reference routines. The packed Q6_K payload was 1,845,248,000 bytes and Fq3p5 used 981,766,144 bytes including scales. These are active projection weights only. The two arms use different encodings and independent inputs. This fixture omits routing, attention, KV and sampling and cannot quantify model quality or end-to-end generation speed. Each arm warms once and averages four passes. Initial layer uploads overlapped the last checks. Timing began after compilation ended.

| M | Q6_K A1 ms | Fq3p5 B1 ms | B2 ms | A2 ms | A/B |
|---|---:|---:|---:|---:|---:|
| 1 | 76.525 | 75.987 | 75.380 | 69.026 | 0.962 |
| 8 | 135.787 | 134.380 | 134.411 | 128.011 | 0.981 |

## Initial isolated ABBA

The earlier run concurrent with Clippy was excluded. Peak sampled temperature in the repeat was 71.921 °C. The GPU `fitq_projection_abba` benchmark uses K=2048, N=16384, deterministic synthetic weights, one warm-up and 32 synchronous calls per arm. A includes embedding lookup and output allocation. B reuses its output and starts with prepared FWHT/A8. All 475,136 values matched SDOT bitwise. Different weight formats encode different test data. The first M=1 baseline is slower than the last, so a tiny lead above the threshold is inconclusive.

| GPU M | Packed Q6_K A1 µs | Fq3p5 B1 µs | B2 µs | A2 µs | A/B | Gate |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1070.88 | 856.48 | 802.79 | 832.33 | 1.147 | 1.120 |
| 4 | 1160.80 | 1109.00 | 1110.58 | 1160.76 | 1.046 | 1.025 |
| 8 | 1406.15 | 1518.54 | 1505.83 | 1405.40 | 0.930 | 1.150 |
| 16 | 1654.67 | 2791.94 | 2825.04 | 1690.38 | 0.596 | 1.050 |

CPU `cargo test --release --locked -p model --test fitq_abba -- --ignored --nocapture` pinned to one performance core. K=2048, N=8192. One warm-up and 16 calls per arm on a repeated synthetic panel, prepared activations on both sides. A uses groups of four interleaved rows, B uses SDOT. The counter reported zero scalar fallbacks. This timing used the benchmark before the array chunk cleanup.

| CPU A and M | A1 µs | Fq3p5 B1 µs | B2 µs | A2 µs | A/B |
|---|---:|---:|---:|---:|---:|
| Q4_K 4 | 833.88 | 1227.74 | 1221.46 | 833.79 | 0.681 |
| Q4_K 8 | 1660.07 | 1681.94 | 1667.07 | 1664.50 | 0.993 |
| Q6_K 4 | 937.02 | 1226.81 | 1229.98 | 941.30 | 0.765 |
| Q6_K 8 | 1888.30 | 1675.36 | 1677.31 | 1875.06 | 1.122 |

## Tuning and requests

A fresh `oxe tune` profile for MiniCPM5 selected three decode cores, four prefill cores, width 16 and Forge off. Largest reported CPU cache 16 MiB. The rotation exceeds 64 MiB. The original team test returned no exact candidate, also with Forge disabled. The revised test rejected four-row GEMM and accepted four-lane GEMV as a placement proxy after finite bitwise checks against individual GEMVs. This gives no evidence that the GEMM itself is exact or that this team maximizes end-to-end throughput. Nanbeige Q6_K lacks the required 2048-column Q4_K panels. Tuning only compares CPU choices.

Run `tools/lab/m2/isolated_modes.py` with `--short`, `OXE_EV_DEPTH=1`, `OXE_SHADOW_STRICT=on`, `OXE_FORBID_FALLBACK=1` and `OXE_THERMAL_PI_TARGET_C=72`. CPU cores 4–7 for both phases, Forge off, file-backed weights, context 4352, microbatch 64, greedy, thinking off, draft cap seven, maximum output 96. Each arm uses a fresh server and a strict priming request. Only warm edits reuse prompt KV. MiniCPM5-15B-A2.5B Q4_K_M uses DSpark and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M. The plain arm has no speculator. Decode rates are server tok/s. These are short calls with cooldowns, with the planner enabled for eligible strict requests. The comparison does not isolate planner effects.

| Workload | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 prose | 21.94 | 10.20 | 18.86 | 22.93 | 22.24 | 14.71 | 12.49 |
| MiniCPM5 code | 18.60 | 10.77 | 21.44 | 61.74 | 50.44 | 15.55 | 12.45 |
| MiniCPM5 cold | 25.83 | 16.39 | 21.03 | 23.64 | 31.07 | 16.02 | 17.89 |
| MiniCPM5 warm | 28.24 | 73.47 | 72.91 | 93.44 | 86.38 | 66.18 | 74.08 |
| Nanbeige prose | 6.35 | 6.09 | 6.05 | 6.00 | 6.08 | 6.12 | 6.00 |
| Nanbeige code | 5.95 | 11.52 | 13.15 | 12.35 | 13.20 | 12.55 | 11.57 |
| Nanbeige cold | 5.62 | 9.19 | 12.07 | 10.84 | 10.96 | 12.55 | 9.22 |
| Nanbeige warm | 6.79 | 33.26 | 38.30 | 39.10 | 39.09 | 39.08 | 33.23 |

SHA-256 of response text matched plain in 16/16 strict comparisons, excluding primes. MiniCPM5 warm edits all generated 22 tokens after 43 cached prompt tokens. Both strict arms accepted 19/19 drafts and all four relaxed arms accepted 20/20. The fast inversion persists with no rejected drafts. The expanding live-copy window in the dense DFlash2 path does not explain the DSpark result.

Peak sampled temperatures during requests were 76.719 °C and 83.569 °C respectively. Maximum process VmHWM was 9,512,468,480 and 4,630,265,856 bytes. All 70 response snapshots reported 0 B VmSwap. Process RSS includes shared file pages and excludes other processes, so subtracting it from 16 GiB cannot establish available system memory.

### Cold shadow probes

The strict prime leaves the cache populated so the normal short series reported zero shadow rows. A separate cold run sent the same Ready prompt to the relaxed alias first in each fresh process. Reproduce with `--shadow` added in `204100d88df570d95fd9506cca3d5f5592b2b576`. Each metrics response showed two compared rows, two matching tokens and zero monitor fallbacks. All eight calls together covered 16 rows. The sample is too small for a quality claim.

| Model | Fast wall s | Turbo wall s | Turbo wall s | Fast wall s | Fast mean KL | Turbo mean KL |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 14.038 | 1.188 | 1.163 | 1.125 | 0.00068056 | 0.00005784 |
| Nanbeige | 9.360 | 3.808 | 3.904 | 3.894 | 0 | 0 |

First calls include substantial cold file traffic. Wall times include the probes and the user request.

## Repeated inventory sweep

The MiniCPM5 strict CPU server ran `--sweep --arms strict` with PI target 70 °C. Same CPU and draft settings as the short calls. Two consecutive passes with no cooldown after priming, no prompt cache hits and two output tokens each. All ten response texts hashed identically. The harness samples the hottest thermal zone every 250 ms and reads process memory after each response. Values are snapshots.

| Pass | Actual prompt tokens | Prefill tok/s | Peak °C | RSS bytes | Anonymous RSS bytes | Swap bytes |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 158 | 14.02 | 70.384 | 8265613312 | 657981440 | 0 |
| 1 | 542 | 38.78 | 73.873 | 9063186432 | 701693952 | 0 |
| 1 | 1046 | 51.16 | 78.475 | 9199747072 | 730300416 | 0 |
| 1 | 2054 | 45.78 | 78.636 | 9344319488 | 787021824 | 0 |
| 1 | 4082 | 37.09 | 79.604 | 9479946240 | 816234496 | 0 |
| 2 | 158 | 53.18 | 77.921 | 9490333696 | 816234496 | 0 |
| 2 | 542 | 61.07 | 78.448 | 9486385152 | 816234496 | 0 |
| 2 | 1046 | 53.52 | 79.102 | 9494462464 | 816234496 | 0 |
| 2 | 2054 | 47.09 | 79.844 | 9392488448 | 816234496 | 0 |
| 2 | 4082 | 36.8 | 79.519 | 9463349248 | 816234496 | 0 |

Anonymous RSS changed by 0 B across the second pass. Total RSS ended 16,596,992 bytes lower than the first 4,082-token endpoint, with file-backed pages varying across requests. This does not demonstrate constant total RSS. The minimum sampled system MemAvailable was 8,237,120 KiB (7.856 GiB) over 389 one-second observations starting during the first request. This is reclaimable system headroom on the Q4_K_M server, separate from the GPU projection fixture. No dynamic team switching was enabled.

## Matched sustained thermal trials

Reproduce with the harness at `b86e62357e399005789604bb7ac9477b2ddbef2e`, using `--sustained --arms strict --prefill-e 0`, then 2 and 4 efficiency cores. Same server and MiniCPM5 settings as above. Each row is a new process with two consecutive 4,130-token requests after priming, no cooldown, zero cached tokens, two generated tokens each. The four performance cores handled decode throughout. PI used `OXE_THERMAL_PI_TARGET_C=67`. Reactive used the default auto setting with the target unset. Rows are in execution order. The first four rows used equivalent local harness variants before those options were exposed. These are paired trials without a full mirrored thermal repeat.

| Prefill team | Mode | First tok/s | Second tok/s | First peak °C | Second peak °C | Max VmHWM bytes |
|---|---|---:|---:|---:|---:|---:|
| 4P | Reactive | 38.94 | 40.00 | 78.212 | 79.159 | 9417146368 |
| 4P | PI | 36.25 | 36.77 | 76.817 | 77.960 | 9472868352 |
| 4P+2E | PI | 40.07 | 41.06 | 74.585 | 75.693 | 9583181824 |
| 4P+4E | PI | 45.28 | 45.34 | 76.510 | 74.916 | 9603121152 |
| 4P+4E | Reactive | 52.52 | 50.53 | 78.449 | 78.673 | 9621766144 |
| 4P+2E | Reactive | 41.28 | 42.21 | 78.716 | 78.037 | 9576103936 |

All 12 responses had the same text SHA-256 and 0 B VmSwap. The fastest tested configuration below 78 °C was 4P+4E with PI at 45.31 tok/s averaged over two requests. The same team under reactive control averaged 51.53 tok/s. PI reduced the measured peak by 2.163 °C and cost about 12% in prefill throughput. On all three teams the reactive baseline was faster. Within-chunk overshoot remains possible and a fixed PI setpoint cannot guarantee a ceiling.

## Qualification status

Rust 1.100.1 passed workspace formatting and locked all-target Clippy with warnings denied. Environment documentation passed two tests. The requested Cargo selector `-p oxe-server` fails because that is the binary name. The library package `server` passed all 25 startup tests including registry uniqueness. The targeted suites passed 34 FITQ tests, 11 GPU unit tests, three thermal tests, two model tuning tests and five server placement, planner and shadow tests. The repository scan reported zero findings.

The GPU throughput gates, same-team thermal speedup, MiniCPM5 warm-edit ordering, constant total RSS and end-to-end Fq3p5 quality and memory proof remain open. These measurements do not qualify a default change.
