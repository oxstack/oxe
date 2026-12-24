# V011-WAVE6-M2-LINUX-FITQ2-VULKAN-MEGA-1

Physical Apple M2 Linux, 16 GiB unified memory, four performance cores (4–7), Vulkan 1.4 on G14G. Combined `07f55193` and `f407c074`. These are experimental results. The release build used Rust 1.99.1, 16 codegen units, no LTO or debug information, and `OXE_FORGE_PROFILE=apple`.

## Fq3p5 projection

Asahi reports shader integer dot support but no acceleration for packed mixed signedness. The device exception is limited to copied Fq3p5 streams on the base Apple M2 Linux Vulkan 1.4 device. Adreno keeps its acceleration requirement. Host imports retain their previous gate.

Run `cargo test --release --locked -p oxe-gpu --features jit,hyperdrive --lib fitq_projection_abba -- --ignored --nocapture`. K=2,048 and N=16,384. Synthetic input-major 112-byte tiles encode 256 weights each. The CPU uses a signed FWHT-128 rotation and dynamic A8 scaling. Vulkan transposes the same activation records on the host into coherent input memory. Compare all finite FP32 outputs against the ARM64 SDOT projection with identical weights, row scales and codec unit.

Each Fq3p5 lane advances four steps of six bits each. The shader takes the previous and current 24-bit windows and shifts them to form all four histories. Circular addressing still handles the first step. The measured build `0504401f` matched 16,384/16,384 outputs at M=1, 65,536/65,536 at M=4 and 131,072/131,072 at M=8 bit for bit (maximum absolute error zero). The test also rejected truncated inputs and a corrupt activation sum before a successful retry.

| M | A | A1 µs | Fq3p5 B1 | Fq3p5 B2 | A2 | A time / B time |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Q6_K packed | 1073.44 | 839.58 | 807.56 | 841.08 | 1.162× |
| 1 | Q6_K raw | 1904.73 | 811.05 | 802.25 | 1894.99 | 2.355× |
| 1 | Q4_K | 813.78 | 795.02 | 782.44 | 779.77 | 1.010× |
| 8 | Q6_K packed | 1403.7 | 3031.15 | 3028.66 | 1376.76 | 0.459× |
| 8 | Q6_K raw | 5845.22 | 3123.31 | 3276.97 | 6022.69 | 1.854× |
| 8 | Q4_K | 1837.35 | 3060.09 | 3006.73 | 1282.56 | 0.514× |

At M=1 the raw Q6_K comparison favors Fq3p5 by 2.35×. Against the Wave 5 packed layout the ratio is only 1.16× and falls to 1.02× if compared with the faster A2 alone. At M=8 packed Q6_K is 2.18× faster than Fq3p5. The two Q4_K M=1 intervals overlap.

Each arm times 32 synchronous projections after one warmup. A includes the embedding read and output allocation in the resident projection fixture. B starts after FWHT and A8 preparation and reuses the output allocation. Both include readback. The formats have distinct synthetic weights. Q6_K uses 210 raw or 212 packed bytes per 256 weights. Q4_K uses 144 bytes (4.5 bpw for these blocks). Model-wide rates depend on the tensor mix.

The [Wave 5](V011-WAVE5-M2-LINUX-EXTREME-TURBO-MEGA-1.md) 9.52 tok/s result includes the entire Nanbeige model. No matching Fq3p5 model was available. The Vulkan plan accepts K up to 2,048 and cannot directly replace all Nanbeige projections. No 13–18 tok/s model result follows from these timings.

## Four performance cores

This machine advertises both `asimddp` and `i8mm`. The Apple Linux auto policy requires dot product on every reported Apple core and skips generated GEMM even here. Disassembly counted 2,496 SDOT in the generated GEMV object and 205,568 in the dense object, with zero SMMLA in either. The excluded GEMM object contained 1,152 SMMLA. The rest of the Linux binary retains its own ISA requirements.

Four concurrent copies of the release FITQ `dispatch` example, one pinned per core. SDOT throughput in decimal GB/s of compressed weights. K=2,048, N=512, median of 21 calls with precomputed activations. Each process also checked I8MM output equality.

| Core | M=1 | M=4 | M=8 |
| --- | --- | --- | --- |
| 4 | 5.7076 | 4.2691 | 3.0711 |
| 5 | 5.7076 | 4.2724 | 3.0832 |
| 6 | 5.7047 | 4.2708 | 3.0815 |
| 7 | 5.7076 | 4.2675 | 3.0686 |

For the generic interleaved GEMV entry point, each process ran ten warmups and 200 timed calls on one pinned core. K=2,048, N=4,096. The `forge_gemv` test measures each format in turn. This is a different entry point from the Wave 5 dense assembly fixture.

| Core | Type | Off µs | Auto µs | Auto µs | Off µs | Off time / auto time |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | Q4K | 177.574 | 176.298 | 176.784 | 173.287 | 0.994× |
| 4 | Q6K | 374.121 | 366.86 | 366.931 | 378.303 | 1.025× |
| 4 | Q8_0 | 149.781 | 145.168 | 144.878 | 153.428 | 1.045× |
| 5 | Q4K | 173.257 | 177.223 | 176.219 | 177.722 | 0.993× |
| 5 | Q6K | 373.582 | 366.936 | 400.063 | 380.878 | 0.984× |
| 5 | Q8_0 | 149.665 | 147.496 | 149.614 | 149.774 | 1.008× |
| 6 | Q4K | 178.386 | 180.161 | 179.555 | 176.061 | 0.985× |
| 6 | Q6K | 374.513 | 366.634 | 365.639 | 402.21 | 1.061× |
| 6 | Q8_0 | 150.581 | 144.952 | 145.014 | 155.24 | 1.055× |
| 7 | Q4K | 225.407 | 247.704 | 243.388 | 236.993 | 0.942× |
| 7 | Q6K | 515.026 | 489.49 | 505.506 | 537.466 | 1.058× |
| 7 | Q8_0 | 217.897 | 204.688 | 195.934 | 167.835 | 0.963× |

The broader auto policy at `59520d0a` lost heavily on Nanbeige. In the initial trial, off versus auto gave 9.37 versus 4.42 tok/s on prose, 24.56 versus 7.57 on code, 15.20 versus 4.18 on cold edit and 36.92 versus 7.76 on warm edit. Stopped that trial during the second auto arm. Generated pairs walked the weights again for each pair of lanes and bypassed dedicated native kernels. The final policy retains native verification, specialized one-lane decode and expert paths. Generic single-vector and dense dot product leaves remain eligible. This comparison does not separate the costs of each bypass.

The production shape test checked 13 shapes across Q4_K, Q6_K and Q8_0 against native reference outputs, including GEMM and one through eight activation lanes. Both auto and forced on passed with `OXE_FORBID_FALLBACK=1`. Auto counted 13 single-lane hits per format before the final Q8_0 subrange test. Forced on counted 533 output rows per format. No illegal instruction or counted fallback occurred on these fixtures.

A separate Nanbeige `oxe qual` strict run used the earlier broader auto build with context 1,024 and four performance cores. The teacher-forced and replay checks passed with top-1 and top-5 agreement 1.0, mean and p99 KL 0, zero lock violations, 825,388 Forge hits and zero reported fallbacks. **Overall qualification failed.** The raw-prompt copy, JSON, tool, edit and three retrieval checks all failed. This run has no paired off control and cannot attribute contract failures to Forge.

## Server

Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M and MiniCPM5-15B-A2.5B Q4_K_M with DSpark. CPU 4–7 for prefill and decode, file-backed weights, context 1,024, microbatch 128, draft cap seven, temperature zero, thinking disabled, maximum 32 output tokens. Every process starts with a short untimed request. Prose asks why ice is slippery, code requests Rust doubling an i32, cold edit renames inc to add_one, and warm edit repeats that request with caching enabled. Cold means prompt caching disabled. OS page cache and temperature can vary across processes.

An initial paced trial spent 5–10 seconds per request in some short prefills. All timing tables below use `OXE_THERMAL_PACE=off` with a separate wait for the hottest reported thermal zone to reach at most 74 °C before every request. These waits are outside the server timings. This isolates short calls and gives no sustained thermal guarantee.

The exact prompts were

```text
Explain in one short sentence why ice is slippery.
Write a Rust function double that doubles an i32. Return only the function, no markdown.
Rename inc to add_one. Output only the updated Rust function.
fn inc(x: i32) -> i32 { x + 1 }
```

### Forge ABBA

Each cell gives prompt / decode tok/s, nano for Nanbeige and mini for MiniCPM5. A fresh process served each arm. The zero prompt rate on warm edits means full prompt reuse. Prompt lengths were 45, 55 and 69 for Nanbeige and 23, 33 and 43 for MiniCPM5.

| Model | Case | Off A1 | Auto B1 | Auto B2 | Off A2 |
| --- | --- | --- | --- | --- | --- |
| nano | prose | 30.29 / 6.38 | 30.52 / 7.04 | 29.38 / 9.37 | 30.64 / 9.38 |
| nano | code | 36.92 / 24.46 | 37.35 / 12.69 | 37.35 / 24.6 | 37.18 / 24.69 |
| nano | cold | 36.44 / 15.19 | 36.61 / 15.18 | 33.63 / 13.67 | 36.46 / 15.21 |
| nano | warm | 0.0 / 39.3 | 0.0 / 39.3 | 0.0 / 39.26 | 0.0 / 39.32 |
| mini | prose | 6.72 / 11.84 | 12.12 / 6.23 | 21.74 / 13.22 | 13.78 / 9.8 |
| mini | code | 30.96 / 17.0 | 27.63 / 8.95 | 43.44 / 17.48 | 13.23 / 6.73 |
| mini | cold | 51.31 / 24.42 | 47.63 / 16.08 | 56.52 / 19.39 | 26.83 / 15.98 |
| mini | warm | 0.0 / 61.94 | 0.0 / 75.06 | 0.0 / 54.67 | 0.0 / 77.03 |

The final Nanbeige warm-edit auto runs are within 0.2% of off. The first auto code run still lost nearly half its throughput. Both the number of drafts and the number accepted varied. MiniCPM5's first prose prefill was particularly slow. File-backed pages were faulting in and no OS page cache reset was attempted. The fixture improvements do not establish an end-to-end gain. Keep Forge off by default.

### Mode comparison

The next two tables share one mirrored six-pass order per model with Forge off. Each pass requested prose, code, cold edit and warm edit in sequence. Every pair of modes appears in ABBA order when the third is omitted. A single server session retains draft history, even when the prompt has no cached KV.

Decode tok/s

| Model | Case | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 9.6 | 9.19 | 9.35 | 28.71 | 20.56 | 38.05 |
| nano | code | 24.65 | 24.68 | 18.45 | 43.83 | 35.52 | 38.37 |
| nano | cold | 15.2 | 21.52 | 19.86 | 29.45 | 34.16 | 39.25 |
| nano | warm | 39.29 | 20.03 | 28.14 | 17.24 | 34.15 | 39.31 |
| mini | prose | 8.31 | 18.15 | 13.06 | 20.34 | 32.33 | 77.96 |
| mini | code | 13.53 | 23.13 | 23.92 | 88.34 | 63.73 | 73.44 |
| mini | cold | 23.9 | 20.86 | 21.19 | 88.14 | 75.67 | 71.82 |
| mini | warm | 8.96 | 77.21 | 82.78 | 61.24 | 77.26 | 75.91 |

Accepted / drafted tokens reported by the server

| Model | Case | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 13/42 | 13/55 | 11/34 | 24/24 | 23/25 | 25/25 |
| nano | code | 23/25 | 23/25 | 21/28 | 26/26 | 25/26 | 27/27 |
| nano | cold | 20/52 | 20/31 | 21/42 | 23/33 | 23/26 | 25/25 |
| nano | warm | 25/25 | 23/27 | 23/33 | 23/33 | 23/26 | 25/25 |
| mini | prose | 2/2 | 9/22 | 10/15 | 7/27 | 24/27 | 29/29 |
| mini | code | 9/11 | 8/10 | 14/19 | 17/17 | 17/17 | 17/17 |
| mini | cold | 13/28 | 15/44 | 15/44 | 20/20 | 20/20 | 20/20 |
| mini | warm | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Wave 5 compared strict first against later modes with different output lengths. Here even the two strict Nanbeige prose calls differ from 9.60 to 38.05 tok/s for identical text. The first accepted 13/42 proposals, the last 25/25. Both strict warm edits accepted 25/25 while turbo accepted 23/33 each time. Rejected candidates cost verification time and repeated content can improve later proposals. The Nanbeige dense policy keeps strict target decisions while limiting the draft vocabulary. Turbo also probes live suffix copies. Neither change guarantees more accepted tokens.

The server previously bounded the turbo copy window but left ordinary neural depth unbounded by the remaining generation budget. The new cap reserves one bonus winner on greedy fast and turbo requests. For example, with three tokens left it requests at most two draft steps. It preserves the strict and sampled schedules. Many answers ended before reaching this limit. These observations do not isolate a single cause for every inversion or show a monotonic speedup.

### Exactness and output checks

Compare six strict response bodies per workload (four Forge arms and two mode passes) with plain decoding from a separate process. The comparison uses full message content. The hashes below show the first ten hexadecimal digits of SHA-256. Counts follow the six-pass order above.

| Model | Case | Plain SHA-256 prefix | Strict matches / 6 | Output counts | Cached counts | First strict / fast / turbo hashes |
| --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 500558d4eb | 6 | 26/26/26/26/26/26 | 0/0/0/0/0/0 | 500558d4eb/500558d4eb/500558d4eb |
| nano | code | 54f641bbd1 | 6 | 28/28/28/28/28/28 | 0/0/0/0/0/0 | 54f641bbd1/54f641bbd1/54f641bbd1 |
| nano | cold | 31a3814d85 | 6 | 27/27/27/27/27/27 | 0/0/0/0/0/0 | 31a3814d85/31a3814d85/31a3814d85 |
| nano | warm | 31a3814d85 | 6 | 27/27/27/27/27/27 | 69/69/69/69/69/69 | 31a3814d85/31a3814d85/31a3814d85 |
| mini | prose | 7019d0c448 | 6 | 32/32/32/32/32/32 | 0/0/0/0/0/0 | 7019d0c448/0d420b4d82/0df24471be |
| mini | code | ae0a8ff4b4 | 6 | 19/19/19/19/19/19 | 0/0/0/0/0/0 | ae0a8ff4b4/ae0a8ff4b4/ae0a8ff4b4 |
| mini | cold | 31a3814d85 | 6 | 22/22/22/22/22/22 | 0/0/0/0/0/0 | 31a3814d85/31a3814d85/31a3814d85 |
| mini | warm | 31a3814d85 | 6 | 22/22/22/22/22/22 | 43/43/43/43/43/43 | 31a3814d85/31a3814d85/31a3814d85 |

The separate cold `verify` requests ran after the mode matrix. Each compared speculative output token IDs and the position, token and FP32 winner digest to a fresh plain replay on the same engine. The warm rows above compare content only.

| Model | Case | Verified | Tokens | SHA-256 of position, token and FP32 winner |
| --- | --- | --- | --- | --- |
| nano | prose | True | 26 | `70e825f432f3b9f82d408ed56347b583c539bf5789731766f70a6bbf65530c19` |
| nano | code | True | 28 | `1482661a36bff27101d83f9e93f4fea18681248d98aa4882a0ac5b75f06a351a` |
| nano | cold | True | 27 | `3f46317b76f907ac07ca10e7a51eb2505d2ffd7a317354139bc5bd861f46aac3` |
| mini | prose | True | 32 | `1ae8e5207b46e60f1dc11119e5c95c83d375f1fb972acf18fc5debd82e485bb3` |
| mini | code | True | 19 | `a65034445013533f3b7c2137b2757ab5662712a7e6c322b8d713897d80a24748` |
| mini | cold | True | 22 | `12df042a87457572972ea3f08a8a764dba2ec5e8522f162eedf028e96fadb44c` |

All 48 strict responses matched their plain reference byte for byte, and all six cold token and FP32 checks passed. The three distinct Rust responses implement doubling or increment as requested. Nanbeige added fences despite the code formatting instruction. Both models used fences for edits. MiniCPM5 changed its prose between modes and both turbo replies stopped mid-sentence at the 32-token limit. In a separate 64-token prose check with the same mirrored order, both turbo replies finished as readable sentences (38 and 36 tokens). This checks coherence only.

**The monotonic speed gate failed on both models.** For example, Nanbeige warm turbo trailed strict on both passes. MiniCPM5's second warm turbo trailed both fast and strict despite 20/20 accepted candidates in all three calls. During the MiniCPM5 mode run the server accumulated over 185,000 major page faults. These timings cannot distinguish paging from compute cost per request. Keep the existing mode defaults.

## Verification

All builds and measured processes ran inside user systemd scopes with `MemorySwapMax=0`. The wrapper required cgroup `memory.swap.max` to read 0 before launch and read `memory.swap.peak` at exit. Host swap total and used were 0 B. The measured scopes reported 0 B peak swap. All 1,648 samples during the final server series read 0 B peak swap. The hottest sampled thermal zone reached 89.490 °C.

Formatting, environment documentation (2), CLI runtime environment scrubbing (1), core record step (1), FITQ (24 passed, 2 PMU tests ignored), Vulkan JIT and JIT-4K (13 each including live tests), FITQ Vulkan integration (3 portable tests, 7 Adreno tests ignored), Forge auto and forced-on fixtures, CPU feature parsing, startup checks (25) and targeted Clippy with warnings denied passed. With pacing disabled for synthetic fixtures the generation and batch filters passed 26 and 53 tests respectively, with three ignored. The tree scanner reported zero findings.

No new runtime variables. The existing build-only `OXE_FORGE_PROFILE` is now recognized as local by startup checks without adding it to the launcher inheritance list.
