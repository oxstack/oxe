# V011-WAVE7-M2-LINUX-FQ3P5-TILED-M8-MEGA-1

Physical Apple M2, Linux aarch64, Vulkan 1.4 Honeykrisp, 16 GiB unified RAM, four performance cores and four efficiency cores. The initial measurements used the code at `cd6fe6d8`, based on `02eab8c5` with main through `261fa0b4`. The final inventory prompt is in `d381477a`. See the separate repeat after integrating main through `cc95167a`. Release Rust 1.99.1 with 16 codegen units, LTO and debug information disabled, `OXE_FORGE_PROFILE=apple` at build time. Experimental measurements only.

## One projection

The previous shader already shared weights within a row group. At K=2,048 and N=16,384 it selected two four-row groups for M=8. The new M2 variant decodes one 16-weight stripe per lane and reuses it across the row tile. It converts packed A8 into two alternating shared banks and accumulates four FP32 partial sums in registers. Every integer partial sum has magnitude at most 128 × 128 × 42 = 688,128. FP32 represents all such integers exactly. The scale accumulation retains block order. Single-row and Adreno paths keep their packed dot shader.

Run `cargo test --release --locked -p oxe-gpu --features jit,hyperdrive --lib fitq_projection_abba -- --ignored --nocapture`. Each arm warms once and measures 32 synchronous projections with readback. A is Q6_K with embedding lookup and output allocation. B is Fq3p5 with precomputed FWHT/A8 and reusable output. Inputs are deterministic and the synthetic weights differ by format. Microseconds per call, speedup = (A1+A2)/(B1+B2).

| M | A layout | A1 | B1 | B2 | A2 | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | packed | 998.22 | 835.68 | 799.15 | 833.74 | 1.121× |
| 1 | raw | 1906.38 | 799.92 | 799.42 | 1907.94 | 2.385× |
| 4 | packed | 1177.63 | 1147.06 | 1147.28 | 1173.76 | 1.025× |
| 4 | raw | 6967.73 | 1142.22 | 1144.81 | 6984.97 | 6.101× |
| 8 | packed | 1619.33 | 1563.05 | 1584.44 | 1397.01 | 0.958× |
| 8 | raw | 5925.45 | 1526.81 | 1543.21 | 5938.66 | 3.865× |
| 16 | packed | 2651.63 | 2927.74 | 2926.18 | 1741.67 | 0.750× |
| 16 | raw | 6073.59 | 2985.60 | 2976.24 | 6024.36 | 2.029× |

M=8 improved from 0.459× in Wave 6 to 0.958× here. It missed the 1.25× target. Packed Q6_K also leads at M=16. Differences between A1 and A2 limit how much confidence to place in small wins. Peak sampled temperature 70.564°C.

The microbenchmark matched 475,136/475,136 finite results bitwise against the ARM64 SDOT reference. With the same command and filter `fitq_model_shapes`, 20 distinct eligible K,N pairs × M=1…16 matched 81,460,736/81,460,736 results, including multi-panel vocabulary heads. The test calls Vulkan directly and fails on any dispatch error. There were zero fallbacks across these 320 cases. The shapes come from the local MiniCPM5 and Nanbeige GGUFs and the Qwen4 configuration. Inputs are synthetic. No Qwen4 checkpoint was available. Scalar gates and other widths outside the FITQ tile contract are excluded. The test does not exercise production model routing. Sampled peak 73.439°C.

## MiniCPM5 projection stack

The local MiniCPM5-15B-A2.5B Q4_K_M has 28 layers. Nanbeige4.3-3B Q6_K has 22. We measured all 28 MiniCPM5 layers with 112 resident projections, combining Q/K/V/gate, then attention output, combined FFN gate/up and FFN down for each layer. The first layer is dense. Later layers take experts 0 through 15 and the shared expert. The bundle keeps original Q6_K blocks and converts Q4_K through local ggml reference routines. Fq3p5 uses a benchmark-only greedy encoder with eight coarse choices, a zero suffix and nearest fine bits. No model-quality claim follows from this encoding.

Run `python3 -I tools/lab/m2/mini_projection_bundle.py "$MODEL" "$GGML_BASE"` with a local ggml library exporting the reference functions. The generator requires a new output file. Then run the Vulkan test command above with filter `mini_projection_stack`. Both formats use independent deterministic input rows for each projection and synchronous readback. Fq3p5 includes identity-rotation A8 preparation. Q6_K includes embedding lookup and output allocation. Each arm warms once and averages four passes.

The packed Q6_K payload is 1,845,248,000 bytes (1.718521 GiB). Fq3p5 with row scales is 981,766,144 bytes (0.914341 GiB), saving 0.804180 GiB (46.79%). These are logical active weight payloads. They exclude driver allocations, scratch, extra scale copies, inactive experts, KV and nonprojection weights. GB/s counts that payload once per pass. Rows/s = M divided by seconds per pass. The projections do not feed one another. Attention, routing, activation functions and token sampling are absent, so rows/s cannot establish generated tok/s. Sampled peak 71.493°C.

| M | Arm | ms | GB/s | Rows/s |
| --- | --- | --- | --- | --- |
| 1 | Q6_K A1 | 77.791 | 23.720 | 12.855 |
| 1 | Fq3p5 B1 | 74.868 | 13.113 | 13.357 |
| 1 | Fq3p5 B2 | 71.302 | 13.769 | 14.025 |
| 1 | Q6_K A2 | 149.371 | 12.353 | 6.695 |
| 8 | Q6_K A1 | 165.319 | 11.162 | 48.391 |
| 8 | Fq3p5 B1 | 139.790 | 7.023 | 57.229 |
| 8 | Fq3p5 B2 | 139.806 | 7.022 | 57.222 |
| 8 | Q6_K A2 | 140.664 | 13.118 | 56.873 |

## Isolated server comparison

Use `tools/lab/m2/isolated_modes.py` with model label `nano` or `mini`, then the target and draft paths. Run `--short` and `--long` separately. The harness launches a fresh process per arm, including the plain reference. Each process first receives the same Ready prompt. The short arm then runs prose, code and an edit with caching disabled, followed by the identical edit with caching enabled. Only the warm edit reuses prompt KV (69 Nanbeige tokens or 43 MiniCPM5 tokens). Each long arm has its own process and a cold inventory lookup. Each model uses the same prompt within an arm comparison. Mirror order makes each pair ABBA when the third mode is omitted.

Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M, MiniCPM5-15B-A2.5B Q4_K_M with DSpark. File-backed weights, CPU cores 4–7 for prefill and decode, context 4,352, microbatch 64, draft depth seven, Forge dispatch off, temperature zero, thinking disabled, 96 generated tokens maximum and `OXE_THERMAL_PACE=auto`. Admission at or below 68.5°C for short calls and 64.5°C for the long prompt. The timing columns use server-reported rates. OS file cache state may vary between processes.

### Warm-edit diagnosis

Before this change in `OxeEngine::select_decode_mode`, the assignment `self.copy_rows = if request.is_fast() { 64 } else { 0 }` enabled the expanding window for both fast modes. Turbo also initialized `self.turbo_copy`. In `try_ws_sam_step` this enables the live override, width cap and edit hint. That can displace the usual SAM proposal. Keeping the draft vocabulary caps and disabling the expanding window for short Nanbeige prompts changed warm acceptance from 23/26 and 23/49 to 25/25 and 25/25 in isolated diagnostic calls. The old 23/33 count was not invariant. Disabling it on cold prompts hurt acceptance. These diagnostics compared counts only and overlapped development activity.

The final change passes the full-cache greedy replay flag through `GenRun` on every resume. Only short Nanbeige DFlash2 replays on Apple M2 Linux skip the expanding window. Existing vocabulary caps, target verification, prompt arithmetic, strict cache taint and cold proposal policy remain in place. This experiment isolates the window policy as a group. It does not distinguish the cost of every branch inside it or establish the same cause for MiniCPM5. MiniCPM5 warm edits accepted 20/20 in every speculative arm even when fast trailed strict.

### Server measurements

Decode tok/s

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 7.63 | 9.31 | 9.25 | 9.38 | 6.77 | 9.39 | 9.38 |
| nano | code | 7.43 | 24.48 | 24.68 | 24.65 | 24.66 | 24.67 | 11.62 |
| nano | cold | 7.80 | 14.99 | 15.12 | 19.35 | 15.77 | 10.12 | 15.21 |
| nano | warm | 7.80 | 39.29 | 39.24 | 39.25 | 39.21 | 39.21 | 39.27 |
| mini | prose | 5.25 | 6.40 | 13.28 | 22.06 | 20.82 | 10.43 | 16.54 |
| mini | code | 4.02 | 17.23 | 31.59 | 32.62 | 27.41 | 15.09 | 20.26 |
| mini | cold | 13.81 | 15.46 | 29.47 | 28.53 | 35.71 | 18.41 | 21.53 |
| mini | warm | 29.14 | 81.06 | 61.35 | 85.09 | 93.98 | 67.80 | 80.17 |

Accepted / drafted

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | — | 13/47 | 13/50 | 13/50 | 13/53 | 13/50 | 13/50 |
| nano | code | — | 23/25 | 23/25 | 23/25 | 23/25 | 23/25 | 21/25 |
| nano | cold | — | 20/52 | 20/30 | 21/45 | 21/45 | 20/29 | 20/52 |
| nano | warm | — | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| mini | prose | — | 12/44 | 6/11 | 13/24 | 13/25 | 8/18 | 2/21 |
| mini | code | — | 12/12 | 12/22 | 8/10 | 12/18 | 8/10 | 13/15 |
| mini | cold | — | 14/40 | 16/32 | 13/28 | 16/34 | 13/28 | 14/40 |
| mini | warm | — | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Whole-prompt prefill tok/s, cold cache

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | 4K | 20.81 | 20.21 | 20.58 | 19.97 | 20.53 | 20.37 | 20.53 |
| mini | 4K | 33.58 | 35.20 | 35.88 | 35.90 | 35.98 | 35.02 | 36.13 |

Output tokens

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 26 | 26 | 26 | 26 | 26 | 26 | 26 |
| nano | code | 28 | 28 | 28 | 28 | 28 | 28 | 28 |
| nano | cold | 27 | 27 | 27 | 27 | 27 | 27 | 27 |
| nano | warm | 27 | 27 | 27 | 27 | 27 | 27 | 27 |
| mini | prose | 33 | 33 | 34 | 38 | 38 | 34 | 33 |
| mini | code | 19 | 19 | 19 | 19 | 19 | 19 | 19 |
| mini | cold | 22 | 22 | 22 | 22 | 22 | 22 | 22 |
| mini | warm | 22 | 22 | 22 | 22 | 22 | 22 | 22 |
| nano | 4K | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| mini | 4K | 2 | 2 | 2 | 2 | 2 | 2 | 2 |

### Response and quality checks

SHA-256 of UTF-8 message content including any Markdown fences. Strict comparisons use both processes against the separate plain process. These checks cover response content only.

| Model | Case | Input tokens | Plain SHA-256 | Strict matches |
| --- | --- | --- | --- | --- |
| nano | prose | 45 | `500558d4ebd20a6f9b3f173223276126353be6cd7adeb08aab4ab033b193f609` | 2/2 |
| nano | code | 55 | `54f641bbd12c680db6a2fcd0c9edea91eb5f5155dbbe2d56e91148d1f77b4dd8` | 2/2 |
| nano | cold | 69 | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` | 2/2 |
| nano | warm | 69 | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` | 2/2 |
| mini | prose | 23 | `7019d0c44824c6c3e48f5ca9259972958785de4b78de96f100f50eadab8e29cc` | 2/2 |
| mini | code | 33 | `ae0a8ff4b4e5af90c7cacce40f9d59bd0fd0dc918509eec86fa060f4db5b0c3b` | 2/2 |
| mini | cold | 43 | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` | 2/2 |
| mini | warm | 43 | `31a3814d85fef4a9cd94696aed4a6d0b1e19add21e743e3fa782b9c399d3cadf` | 2/2 |
| nano | 4K | 4106 | `d1068beeb96a6a79937661d5cc9f290dddaa5730e64b7ab2b238078a1194c614` | 2/2 |
| mini | 4K | 4082 | `d1068beeb96a6a79937661d5cc9f290dddaa5730e64b7ab2b238078a1194c614` | 2/2 |

All short responses finished with a stop signal. After stripping fences, the three distinct Rust functions compiled and passed checks for −999, −1, 0, 1, 2 and 999. Nanbeige added code fences despite the formatting instruction. Both models fenced edits. The prose answers were readable single sentences. MiniCPM5 varied its explanation with mode. This is a narrow coherence check. The plain Nanbeige pilot on an earlier 4,088-token repeated-word prompt reached the 96-token limit. We dropped that prompt before the full series and used a varied inventory with one known final item for all long arms.

**The zero-inversion gate failed.** Nanbeige warm draft counts are now identical, but the strict pass still narrowly leads. MiniCPM5 fast warm trails strict in both directions. Prose and cold-edit draft counts also vary between fresh processes. No default mode change or general monotonic speed claim follows from these data.

All 14 inventory calls returned the expected word “compass” and stopped normally. The initial series had 20/20 strict response matches across all five workloads. Sampled peaks were 82.576°C and 76.073°C on short prompts for Nanbeige and MiniCPM5 respectively, and 83.057°C and 79.772°C for inventory. An earlier plain pilot overlapped compilation and reached 87.475°C. We stopped it and restarted the series after cooldown.

## Repeat after integration

Main merged the updated #751, #747 and #750 during measurements. The integrated server at `bea8f943` preserves main’s greedy control selection and depth restoration. We repeated the short matrix and the live Vulkan shape sweep. The 4K and projection timing tables above remain from the first build. The shape sweep again matched all 81,460,736 outputs. The short arm setup stayed identical.

Decode tok/s

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 7.78 | 7.29 | 9.34 | 9.38 | 9.38 | 9.29 | 9.30 |
| nano | code | 7.63 | 24.35 | 24.68 | 24.57 | 24.66 | 24.66 | 12.49 |
| nano | cold | 7.80 | 15.13 | 21.55 | 19.38 | 19.37 | 21.52 | 14.99 |
| nano | warm | 7.80 | 39.28 | 39.25 | 39.25 | 39.29 | 23.03 | 39.26 |
| mini | prose | 9.13 | 10.47 | 13.49 | 10.37 | 15.92 | 16.09 | 21.14 |
| mini | code | 6.96 | 22.24 | 24.69 | 12.85 | 25.77 | 25.39 | 28.97 |
| mini | cold | 17.98 | 25.52 | 28.77 | 22.82 | 24.07 | 26.25 | 35.64 |
| mini | warm | 13.67 | 81.66 | 75.02 | 94.37 | 93.54 | 72.61 | 81.80 |

Accepted / drafted. A dash indicates no draft count in the response.

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | — | 12/44 | 13/50 | 13/50 | 13/50 | 13/52 | 13/52 |
| nano | code | — | 23/25 | 23/25 | 23/25 | 23/25 | 23/25 | 23/23 |
| nano | cold | — | 20/52 | 20/31 | 21/45 | 21/45 | 20/31 | 20/52 |
| nano | warm | — | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 | 25/25 |
| mini | prose | — | 11/52 | 13/47 | 2/2 | 15/45 | 13/45 | 10/13 |
| mini | code | — | 14/18 | 14/23 | — | 12/14 | 12/20 | 11/15 |
| mini | cold | — | 16/32 | 16/32 | 7/15 | 15/34 | 16/29 | 16/31 |
| mini | warm | — | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Output tokens

| Model | Case | Plain | Strict | Fast | Turbo | Turbo | Fast | Strict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano | prose | 26 | 26 | 26 | 26 | 26 | 26 | 26 |
| nano | code | 28 | 28 | 28 | 28 | 28 | 28 | 28 |
| nano | cold | 27 | 27 | 27 | 27 | 27 | 27 | 27 |
| nano | warm | 27 | 27 | 27 | 27 | 27 | 27 | 27 |
| mini | prose | 33 | 33 | 34 | 38 | 39 | 34 | 33 |
| mini | code | 19 | 19 | 19 | 19 | 19 | 19 | 19 |
| mini | cold | 22 | 22 | 22 | 22 | 22 | 22 | 22 |
| mini | warm | 22 | 22 | 22 | 22 | 22 | 22 | 22 |

All 16 strict answers matched the same plain digests as above. Every response stopped naturally. The two MiniCPM5 turbo prose answers differed slightly in wording. The code outputs were unchanged. Nanbeige fast reached only 23.03 tok/s on its second warm pass with 25/25 accepted. The proposal fix does not eliminate latency variance. Sampled peaks were 84.353°C for Nanbeige and 75.873°C for MiniCPM5.

## Checks

Every measured process ran under a user systemd scope with `MemorySwapMax=0` and a verified zero cgroup swap limit. The recorded peak swap was 0 B. Host swap was disabled. Thermal readings are the maximum across available zones sampled approximately every 150 ms. Compilation ran separately and exceeded the benchmark temperature threshold.

Formatting and Clippy with warnings denied passed, including an additional GPU and FITQ test build with JIT and hyperdrive enabled. Clippy used CI Rust 1.100.1. The host default 1.99.1 reported unrelated loop lints. The M2 replay policy, environment key uniqueness, launcher scrubbing, environment documentation and FITQ tests passed (26 FITQ tests, two PMU tests ignored). Three portable Vulkan integration tests passed, seven Adreno-only tests were excluded. The live M2 tests are detailed above. The repository scanner found zero issues. No new runtime environment keys.
