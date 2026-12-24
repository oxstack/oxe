# V011-YEAR2-GSQ-RCO-TUNE-SPEC-MEGA-1

## Evidence and scope

Wave 9 at `9ef2383e` includes the #752 head `d949dea0`. Main at `cc95167a` added a separate cyclic Fq3p5 tile encoder. The merge keeps that API and the Wave 9 archive writer. The optional #756 head `37bc9dea` conflicted in eight files and was excluded.

These are fixture measurements and ARM64 QEMU correctness checks. No physical throughput, RAM residency, model perplexity or accelerator qualification is claimed.

## Precision allocation

```sh
oxe pack-fitq2 MODEL --out DIR --rco-budget-bpw 4.5
oxe pack-fitq2 MODEL --out DIR --rco-budget-gib 12
oxe pack-fitq2 JOINT --out DIR --rco-budget-bpw 5 --rco-draft-weight 1.5
```

Use a standalone directory. The source-bound `.fitq2` overlay keeps its existing SQNR gate. For joint packing, supply one checkpoint with draft tensor names prefixed by `drafter.`. The optional multiplier prices draft distortion using an externally chosen sensitivity. The compiler does not learn an acceptance model from prompts.

The first pass encodes eligible matrices at Fq3p5, Fq4 and Fq6. It scores each candidate by element count times the sum of measured KL and noise-to-signal power, weighted for attention, shared experts, edge layers and draft sensitivity. Norms, routers, embeddings and output heads retain exact storage. GGUF conversion uses the decoded input values as the reference for quantized matrices.

A multiple-choice knapsack keeps the nondominated byte and loss pairs. Grouping matrices by width accounts for each shared sign vector once. The second pass emits only the selected encodings. Costs include streams, row scales, signs and exact tensor payloads. Container headers, padding, KV, scratch and runtime overhead are outside that budget. Limits of 131,072 live frontier entries and four million back pointers bound the search. Exhaustion returns an error without publishing a partial archive.

The named budgets are 3.5 bpw for `--profile fast` and 2.5 for `--profile turbo`. A 112-byte Fq3p5 tile already costs 3.5 bpw before scales and signs. Both targets are therefore infeasible for a conventional all-floating checkpoint on this ladder. Packing reports the minimum payload and refuses an infeasible assignment. Lower-bit native GGUF input support does not provide a lower-bit FITQ encoder.

## Calibrated grid refinement

For a supplied diagonal, alternate cyclic trellis search with per-row least squares in rotated coordinates. Keep a new scale and stream pair only if weighted squared error and weighted KL both hold or improve. Uncalibrated packing retains one pass. The decoder consumes the same streams and FP32 scales.

| Fq3p5 calibration fixture | Weighted SQNR (dB) | Weighted KL |
| --- | ---: | ---: |
| Wave 8 rounded baseline | 25.32 | 0.000500 |
| Refined, same 16 × 128 fixture | 25.461033 | 0.0004872005 |

The fixture gives every fourth rotated column weight 100 and all others weight 1. The gain is 0.141 dB and the KL reduction is about 2.56% against the rounded baseline. This measures the fixture's weighted objective. The refined raw SQNR was 15.76094 dB.

## Mixed GGUF and decode scratch

The native row-major kernels read Q2_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S from source blocks. The kernels share group decoding across embedding rows, Q8_K GEMV and four-row interleaved activations. Existing Q3_K, Q4_K and Q6_K panel layouts keep their storage IDs. The ARM64 tests cover ten formats in a single GGUF, equality across projection entry points, zero recorded Forge fallbacks, and a miniature mixed MoE model loaded twice with different thread counts. The dequantized dot check shares the grid decoder. Independent production checkpoint comparisons remain useful.

Dense overlay attachment reserves one workspace per worker, with an aggregate 128 MiB ceiling. The worker prepares each 128-value block directly from lane inputs into block-major storage and slices the output to active rows. The allocation probe covers activation preparation and projection with 1, 4, 8 and 16 lanes. The RoPE audit found existing position or lane storage in the CPU engine and no per-length series of retained RoPE tables in the generation loop.

## Opt-in CPU tuning

`oxe tune MODEL.gguf` computes or reads a Linux ARM64 profile. `OXE_AUTO_TUNE=auto` uses it for default CPU placement on engine startup. Explicit CPU and draft settings retain priority. The default is off.

The cache key hashes model contents, tensor types, version, CPU architecture, features, allowed teams, LLC size, CPU backend and available graphics device identifiers. Profiles under the user cache directory in `oxe/tune` contain a digest, team sizes, verify width and a single-lane Q4_K Forge flag. The reader enumerates legal records and checks their checksum. This detects corruption and constrains values, without authenticating the writer. Publication syncs a temporary file, renames it and syncs the directory.

Calibration requires more than four times the largest reported LLC in distinct 2048-column Q4_K panels. The weight arena is capped at 512 MiB. Unknown cache size, insufficient panels, low memory or failed numerical witnesses leave default placement intact. Team trials compare single-token GEMV and four-row GEMM against single-row results. Verify candidates use widths 4, 8 and 16. Forge trials require a detected supported CPU and no explicit dispatch override. Every admitted output must be finite and bitwise equal. With both tuning and FITQ2 set to auto, dense overlays additionally require a separate cold working set, exact outputs and lower elapsed time. This check runs at attachment. Lossy overlays generally fail that gate.

## Proposal pricing and shadow checks

`OXE_EV_DEPTH=1` enables the existing request-local strict greedy controller. It now times plain decode and prices candidate widths by expected committed tokens per millisecond. Recorded wall time includes draft, verification, cold fetches and head work. The marginal floor uses calibrated expert fanout on Qwen4 or accumulated HYDRA slopes when available. Cold misses and head work are not separately instrumented. A zero-depth decision uses plain decoding. The verifier and sampling rules remain unchanged.

| Simulated tree | Expected committed tokens | Time (ms) | Tokens/s |
| --- | ---: | ---: | ---: |
| A | 4.2 | 35 | 120.00 |
| B | 3.8 | 21 | 180.95 |

The planner chooses B, a simulated 50.79% gain. The engine-controller test also makes plain decode win when both trials become expensive.

`OXE_SHADOW_STRICT=auto` probes every 32nd eligible ordinary greedy relaxed request. `on` probes every eligible request and `off` is the default. Eligibility requires a prompt of at most 128 tokens, a vocabulary of at most 262,144, and room for four outputs. Paired ephemeral probes suppress streaming, disable prompt caching and compare full rows until the paths diverge. A mismatch, invalid row, KL above 0.01 or three consecutive slower probes switches the worker to strict generation. Only aggregate counts and rates appear in the JSON `/v1/status` and `/metrics` responses. The probe does not cover sliced or native batch requests.

## Verification

- Native FITQ passed 18 tests. Focused model, CLI and server runs passed 6, 3 and 13 tests respectively, including environment key uniqueness and scrubbing. Both GGUF environment documentation tests passed.
- GCC and Clang ARM64 QEMU each passed 33 FITQ tests with two hardware PMU tests ignored, five focused model tests, the Forge reduction-order test and the GEMM comparison. Forge verification used `OXE_FORGE_DISPATCH=on` and `OXE_FORBID_FALLBACK=1`.
- Formatting, workspace all-target Clippy, the five-package flash all-target Clippy run and the tracked-tree scan are the local release checks. Physical testing on Apple M4 Pro, Apple M2, Snapdragon X Elite and Snapdragon X Plus remains outstanding.
