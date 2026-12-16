# M4 Pro verification panels and paired LUT4

**Keep both engine changes opt-in.** Paired LUT4 alone improved five of seven live throughput medians, but code fell 18.43% and edit fell 4.03%. The FP32 router beat NEON in all 69 isolated comparisons. Fused Q8_0 lost 91 of 92 eight-worker comparisons. Combining the opt-ins improved warm edit by 12.11%, while sampled prose fell 45.57%. Neither live configuration met the promotion rule.

## Live Qwen4 results

The model was Qwen4-35B-A3B-UD-Q4_K_S on a 48 GiB M4 Pro with eight performance cores and four efficiency cores. Each series has a fresh plain reference with speculation disabled. The six speculative processes ran A B / B A / A B. A was always main. Each B used one of the configurations below. The comparisons use each series' own control because the host was shared and clocks and background load varied. No runs were discarded. Medians of three processes describe these runs. They are insufficient to attribute a difference to a particular kernel.

Speculative processes used strict mode, native MTP and default SAM, Metal auto, one sequence, context 18,432, ubatch 2,048, eight decode and eight batch threads, the resident 18.06 GiB expert cache and a fresh cache directory per process. Idle reprefill was off. The first two rows are whole-prompt prefill tokens/s with 64 output tokens each. All other rates are predicted tokens/s. Prose used 44 input tokens and 128 output, code 53 and 160, edit 985 and 192. Warm edit reused all 985 prompt tokens. Sampled prose used 48 output tokens at temperature 0.6 with seed 42. Only warm edit allowed prompt reuse. RSS is the median of process peaks from wait4. Idle CPU uses the process CPU time delta over three seconds after two seconds of settling. Zero means no change at the timer's resolution.

### Paired LUT4 only

The first trial binary contained the dispatcher and test changes before the router extension and startup variable registration. The diagnostic about an unknown variable in this build was from the startup registry. The dispatcher reads the variable directly. The final binary registers it as a Boolean.

| Workload | Main | Paired | Change |
|---|---:|---:|---:|
| 4,096 prefill | 353.570 | 355.733 | +0.61% |
| 16,384 prefill | 331.112 | 340.034 | +2.69% |
| Prose | 58.478 | 59.936 | +2.49% |
| Code | 66.575 | 54.304 | -18.43% |
| Edit | 60.343 | 57.910 | -4.03% |
| Warm edit | 127.042 | 128.450 | +1.11% |
| Sampled prose | 55.829 | 65.136 | +16.67% |
| Peak RSS (GiB) | 19.506 | 19.514 | +0.009 |
| Idle CPU (%) | 0.000 | 0.000 | +0.000 |

The main warm-edit runs included 34.40, 127.04 and 131.67 tokens/s. A 1.11% difference between medians is small relative to the spread. The Metal prefill rows measure the whole server workload and cannot isolate CPU expert packing.

### Paired LUT4 and ordered FP32 router

The second series used the final release-mode candidate with both `OXE_LUT4_PAIRED=1` and `OXE_SME2_ROUTERS=1`. The control used neither option. This measures the combination. It does not isolate the effect of the router.

| Workload | Main | Both | Change |
|---|---:|---:|---:|
| 4,096 prefill | 352.783 | 343.387 | -2.66% |
| 16,384 prefill | 363.690 | 368.361 | +1.28% |
| Prose | 62.318 | 60.143 | -3.49% |
| Code | 64.898 | 66.593 | +2.61% |
| Edit | 62.014 | 65.896 | +6.26% |
| Warm edit | 124.821 | 139.939 | +12.11% |
| Sampled prose | 77.430 | 42.144 | -45.57% |
| Peak RSS (GiB) | 19.533 | 19.494 | -0.039 |
| Idle CPU (%) | 0.000 | 0.000 | +0.000 |

## Numerical checks

Each configuration matched its plain reference on **18/18 greedy requests** (six cases across three processes), both for token IDs and for UTF-8 SHA-256. The speculative controls also matched plain. Sampled requests are performance observations only. In the combined series the main processes accepted 28, 28 and 17 draft tokens. The candidates accepted 17, 24 and 19. Sampled output hashes varied within arms. A fixed seed does not establish distributional parity.

The diagnostic builds reset the engine before each width, decoded the same 44-token prefix and verified the first 1, 4, 8, 12, 16, 17 or 25 tokens of the edit request. Main, paired only and paired plus ordered router produced byte-identical finite FP32 logits for all 83 rows of 248,320 entries (20,610,560 values per comparison, 0 ULP, KL 0). Diagnostic-only first-hit markers confirmed paired widths 2–8 and all seven router widths, including the 16+1 and 16+9 splits. These markers were absent from timed servers. The comparisons establish parity with main on the same backend and schedule. They do not measure cross-backend accuracy against an independent FP32 or llama.cpp implementation. No backend default, KV layout or persisted state identity changes.

## Paired LUT4

On the 48 GiB Apple M4 Pro, the Qwen4-35B-A3B-UD-Q4_K_S sidecar has eight IQ4_XS gate/up layers and 32 Q4_K layers. The paired path concerns those eight layers, and only work that reaches the batched CPU gate/up dispatcher with two through eight routed tokens. The other layers, singletons, separate gate and up calls and wide row tiles keep their prior implementations.

The narrow assembly kernel packs each pair of Q8_K rows once, duplicating the last input for odd widths. At K = 2,048 each pair occupies 4 KiB. The integrated call uses the existing C ABI, the existing stack allocation and exactly one destination per real lane for each matrix. It does not change sidecars, attention, KV, sampling or acceptance.

The test used distinct gate and up weights for IQ4_XS, IQ3_S and IQ3_XXS, K = 2,048, 512 rows and 1–8 lanes. It compared every output bit with two separate calls and checked guards on both ends of every lane. No guard changed. The IQ4_XS microbenchmark below shows separate → paired in µs and their ratio. Each entry is the median of three process means, with 10 warmups and 70 timed calls per path. Both timed paths use the same destination addresses. Sequential timing and uncontrolled clocks limit precision.

| Lanes | 64 rows | 512 rows |
|---:|---:|---:|
| 2 | 5.2 → 5.1 (1.02×) | 79.7 → 86.6 (0.92×) |
| 3 | 15.1 → 15.0 (1.01×) | 99.7 → 84.5 (1.18×) |
| 4 | 11.0 → 10.9 (1.01×) | 79.7 → 73.5 (1.08×) |
| 5 | 12.2 → 12.1 (1.01×) | 90.0 → 83.3 (1.08×) |
| 6 | 10.5 → 10.4 (1.01×) | 82.2 → 82.2 (1.00×) |
| 7 | 13.1 → 13.0 (1.01×) | 103.4 → 103.1 (1.00×) |
| 8 | 13.3 → 13.1 (1.02×) | 103.5 → 102.8 (1.01×) |

## Complete projections

The Q8_0 path won 86/92 single-worker cases and 31/92 four-worker cases. At eight workers only 4,096 → 2,048 at T = 18 had a lower SME2 median. Even that case lost two of three paired sweeps. No consistent eight-worker threshold qualified, so Q8_0 stays lab-only. The conditional Q6_K or Q4_K stretch work was skipped.

Each cell gives **NEON → SME2 in µs (NEON time / SME2 time)**. Values above 1× favor SME2. The [receipt](V090-NIGHT-M4-SME2-FUSED-AND-PAIRED-LUT4.json) includes all widths from 4 through 25 plus 1. Synthetic weights and inputs are seeded. Each measurement is the median of three process medians. Each process timed 21 calls per arm after two warmups with alternating order. The receipt retains the three per-process medians for each arm. Each pair checks finite reference values and byte equality over every output. The worker count is the number of equal row partitions submitted synchronously to Grand Central Dispatch, without affinity. One worker runs inline.

* **Q8_0** starts from FP32 activations on both paths. Time includes production Q8_0 quantization, activation interleaving, parallel scheduling, integer products, scale conversion, FP32 accumulation and output stores. The comparison calls the release I8MM variant of `oxe_vl_q80_nlanes`. SME2 transposes four-byte words at weight load time. Each block of 16 channels stores 32 bytes of FP16 scales and 512 signed bytes, the same byte count as 16 original blocks. One streaming region per worker and group of at most 16 tokens covers every output panel and K block. Eight SMOPAs form each 32-element dot. Four ZA rows at a time move into registers for conversion and FMA in block order. No integer product matrix is materialized. Width 25 reads the weight panels twice.
* **FP32** uses the release vector dot against the existing ordered FMOPA leaf. Both see FP32 inputs. SME2 time includes activation transposition, the output copy and the tail. The packed order preserves the sixteen NEON accumulation chains and the final reduction order. The engine uses one streaming worker for the whole projection and retains the router barrier. The 4- and 8-worker SME2 columns quantify splitting the projection across workers in the lab. The graph already supports an opt-in packed router through 16 rows. This patch reuses its scratch for rows 17–25, with whole-projection fallback. Packed weights cost 2 MiB per layer, up to 80 MiB for Qwen4-35B.
* Both sides use resident weight layouts. The receipt reports the single SME2 weight conversion separately, repeated as metadata for each shape. The lab holds both weight layouts for comparison. No Q8_0 copy is added to the engine. These measurements exclude model loading, routing softmax and the rest of the server.

### Q8_0 2048 → 8192

| T | 1 worker | 4 workers | 8 workers |
|---:|---:|---:|---:|
| 1 | 228.2 → 307.4 (0.74×) | 118.8 → 292.1 (0.41×) | 91.0 → 167.8 (0.54×) |
| 4 | 405.8 → 356.0 (1.14×) | 127.0 → 310.0 (0.41×) | 83.1 → 176.0 (0.47×) |
| 8 | 757.8 → 589.2 (1.29×) | 212.7 → 592.6 (0.36×) | 124.4 → 315.8 (0.39×) |
| 12 | 1146.3 → 866.2 (1.32×) | 318.5 → 870.1 (0.37×) | 178.7 → 457.2 (0.39×) |
| 16 | 1504.8 → 1125.0 (1.34×) | 404.8 → 1148.0 (0.35×) | 228.2 → 597.0 (0.38×) |
| 25 | 2684.2 → 1994.0 (1.35×) | 1031.5 → 1273.2 (0.81×) | 607.7 → 1016.3 (0.60×) |

### Q8_0 2048 → 12288

| T | 1 worker | 4 workers | 8 workers |
|---:|---:|---:|---:|
| 1 | 352.5 → 492.5 (0.72×) | 185.3 → 436.4 (0.42×) | 163.1 → 247.2 (0.66×) |
| 4 | 624.6 → 577.5 (1.08×) | 196.0 → 381.5 (0.51×) | 191.0 → 257.7 (0.74×) |
| 8 | 1159.9 → 878.2 (1.32×) | 311.9 → 861.9 (0.36×) | 284.0 → 459.0 (0.62×) |
| 12 | 1736.9 → 1303.9 (1.33×) | 462.4 → 977.1 (0.47×) | 414.7 → 680.1 (0.61×) |
| 16 | 2273.0 → 1678.8 (1.35×) | 604.8 → 1718.9 (0.35×) | 533.3 → 895.3 (0.60×) |
| 25 | 3956.9 → 2959.4 (1.34×) | 1700.9 → 1521.0 (1.12×) | 902.4 → 1309.8 (0.69×) |

### Q8_0 4096 → 2048

| T | 1 worker | 4 workers | 8 workers |
|---:|---:|---:|---:|
| 1 | 111.5 → 152.3 (0.73×) | 77.5 → 120.7 (0.64×) | 74.4 → 115.0 (0.65×) |
| 4 | 237.6 → 160.5 (1.48×) | 133.2 → 112.0 (1.19×) | 106.5 → 116.2 (0.92×) |
| 8 | 405.5 → 292.5 (1.39×) | 194.1 → 173.0 (1.12×) | 138.7 → 168.5 (0.82×) |
| 12 | 636.5 → 440.2 (1.45×) | 273.5 → 241.4 (1.13×) | 177.6 → 206.0 (0.86×) |
| 16 | 808.6 → 579.1 (1.40×) | 354.8 → 313.4 (1.13×) | 233.4 → 316.0 (0.74×) |
| 25 | 1436.5 → 980.5 (1.47×) | 635.5 → 525.8 (1.21×) | 361.7 → 525.3 (0.69×) |

### Q8_0 2048 → 2048

| T | 1 worker | 4 workers | 8 workers |
|---:|---:|---:|---:|
| 1 | 50.8 → 74.6 (0.68×) | 36.8 → 72.2 (0.51×) | 52.0 → 75.5 (0.69×) |
| 4 | 101.0 → 73.8 (1.37×) | 69.3 → 73.8 (0.94×) | 64.3 → 80.5 (0.80×) |
| 8 | 190.0 → 139.0 (1.37×) | 109.0 → 99.3 (1.10×) | 84.6 → 102.0 (0.83×) |
| 12 | 284.5 → 207.2 (1.37×) | 148.7 → 129.9 (1.14×) | 113.0 → 134.4 (0.84×) |
| 16 | 377.0 → 275.2 (1.37×) | 184.8 → 167.9 (1.10×) | 126.9 → 167.4 (0.76×) |
| 25 | 655.7 → 484.1 (1.35×) | 299.3 → 274.1 (1.09×) | 191.7 → 279.9 (0.68×) |

### FP32 router 2048 → 256

| T | 1 worker | 4 workers | 8 workers |
|---:|---:|---:|---:|
| 1 | 27.4 → 9.5 (2.87×) | 25.8 → 17.3 (1.49×) | 29.6 → 12.8 (2.32×) |
| 4 | 107.5 → 15.2 (7.05×) | 74.7 → 27.4 (2.73×) | 70.7 → 28.4 (2.49×) |
| 8 | 214.0 → 20.9 (10.25×) | 120.3 → 33.0 (3.65×) | 95.8 → 53.5 (1.79×) |
| 12 | 322.1 → 27.9 (11.55×) | 167.9 → 44.8 (3.75×) | 116.3 → 57.9 (2.01×) |
| 16 | 429.0 → 34.8 (12.33×) | 205.1 → 44.9 (4.57×) | 132.8 → 60.1 (2.21×) |
| 25 | 672.1 → 57.8 (11.63×) | 196.7 → 67.3 (2.92×) | 187.5 → 86.3 (2.17×) |

## Reproduction

Use Rust 1.100.1, Apple Clang 21.0.0, macOS 27.2.1 and the pinned production ggml archives including the M1 build. Keep OpenMP_ROOT unset. The lab executable checks SME, SME2, I8MM, FP32 and integer arithmetic and 512-bit streaming length before entering a panel. Its separate assembly and ACLE translation units are compiled only by the lab script. Neither enters the Cargo build.

```sh
cargo build --locked --release -p server --features flash
tools/lab/m4-panels/run.sh target/release/build/kernels-sys/*/out
cargo test --locked -p qwen4exp --lib lut4 -- --nocapture
cargo test --locked -p kernels-sys --lib ordered::tests
```

Use the [round-one driver at d0c437bf](https://github.com/oxstack/oxe/tree/d0c437bf5f5e59cf50d4c6c3143626cb21b05691/tools/lab/m4-night) and the v0.5.18 tag for the prompt fixture. Build the main binary at [8911306f](https://github.com/oxstack/oxe/commit/8911306f216b4751ac19d7ed0462c6babbabeb69). Set `OXE_LUT4_PAIRED=1` on trial processes only and also set `OXE_SME2_ROUTERS=1` for the combined trial. Run the projection lab and isolated LUT4 test three times each. Hash the UTF-8 bytes of the completion content in addition to the driver's little-endian u32 ID hash. Supply `--probe-ids` for the teacher-forced test. In disposable trees append probe.rs to the Qwen4 engine, use widths 1, 4, 8, 12, 16, 17 and 25, and build driver.rs as the server example night with Flash. Use separate working directories and compare each width file byte for byte. Source paths, prompts, generated text and model files are excluded from the receipt.
