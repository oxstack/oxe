# W6-3 • FITQ2 on ARM64 NEON

The Snapdragon X Plus ran Linux release builds of Qwen4 FITQ2 on eight Oryon cores. The live runs and QSA tests used six CPU workers. Hexagon and Adreno were idle for these workloads. The baseline was `aea675f8`.

## Sparse attention

At position 4096 the index scores 1,024 completed pools and retains 512. Each NEON lane tracks one query against a shared FP16 key. Widening uses FCVTL, followed by separate FP32 multiply and add in dimension order. Fusing the operations could change tie ordering. A single query token can split the score list across workers. Multiple tokens already run on separate workers.

Full blocks expand Q8_0 keys directly into four transposed lanes and Q4_0 values into the existing FP32 rows. Incomplete blocks keep the production row decoder. With eight query heads per KV head, two groups of four read each block at T=1.

| Median time per call, µs | A | B | Time saved |
| --- | ---: | ---: | ---: |
| Scalar to NEON selection, one worker | 345.440 | 92.010 | 73.4% |
| NEON selection, one to six workers | 92.365 | 42.035 | 54.5% |
| Expand 1,026 blocks, one worker | 526.106 | 415.065 | 21.1% |
| T=1, width 1 to 4 alone | 921.255 | 902.479 | 2.0% |
| T=1, all attention changes | 1,027.614 | 927.390 | 9.8% |
| T=4, all attention changes | 3,493.549 | 2,946.667 | 15.7% |

The QSA harness times selection, unpacking, attention and an output check for 16 heads and two KV heads. It excludes projections and cache append. The width comparison keeps the new scorer and unpacker on both sides. T=4 already used width 4. Each microbenchmark ran one warm-up ABBA cycle and five measured cycles. The table reports the median of ten block means per side. Each block included 50 selection calls or five attention or unpack calls.

```sh
cargo test --release -p qwen4exp --lib fitq_engine::
cargo test --release -p qwen4exp --lib qsa_abba -- --ignored --nocapture
```

The parity suite checks FP16 pool dots, causal selection and four-head output against ordered scalar arithmetic for T in {1, 2, 4, 8, 16} starting at positions {16, 256, 2052, 4096}. It also compares direct blocks with production dequantization down to the sign of zero. All cases passed with zero absolute error.

## Per-token work

Isolated release-style microbenchmarks used one pinned core and the same ABBA schedule. The table uses the first complete series for each operation.

| Work per call | A, ns | B, ns |
| --- | ---: | ---: |
| GDN, separate 128 × 128 checkpoint, Rust copy and update to ordered assembly | 4,909 | 2,988 |
| RMS, four groups of 2,048, sequential to interleaved | 8,861 | 2,687 |
| RoPE, 16 heads at the same cached position | 7,397 | 163 |
| Router, 64 rows of 256 experts, top 8 | 42,140 | 14,431 |

GDN already used assembly on Linux. Its comparison measures the old portable computation against the kernel now available to Apple Silicon. RoPE caches one position per thread and shares 32 precomputed frequencies. The reported warm rotation excludes cache misses. Grouped RMS preserves the addition order within each row. Router selection skips eight scores at once only if they are all below the current cutoff. Equal scores use the original expert ID ordering and signed-zero comparison.

Single-row RMS unrolling tied at 128 elements and gave 2,215 vs 2,214 ns at 2,048. Exact SiLU with separate exponentiation and vector arithmetic in groups of 4, 8, 16, 32 and 64 took 0.4–6.1% longer on 512 elements. Both original loops remain in place.

## Assembly verification

The FITQ build step compiles the ordered kernels and BF16 panels once per target. The BF16 wrapper preserves raw assembly inclusion for Linux device tests. The Linux executable contained all nine native symbols. The isolated `build.rs` FITQ block cross-compiled both sources for `aarch64-apple-darwin` with Clang and archived them with LLVM. The Darwin linker loaded the full archive into an ARM64 Mach-O dylib with no unresolved symbols. All nine exports had the leading underscore. This host lacked the Apple SDK and Metal toolchain. Full macOS crate compilation, execution and performance remain unverified.

## Live Qwen4-35B-A3B FITQ2 3bpw

Four independent processes ran in ABBA order with strict CPU arithmetic, default placement, a 512 MiB streamed expert cache, the default repeated prompt, 2,052 input tokens and nine generated tokens. The example processes the prompt in chunks of 2,048 and four. The first generated token comes from the prefill logits. The decode rate covers eight subsequent model calls and includes row hashing. No application warm-up or prefix reuse was used. OS file cache state varied between runs. Loading and checkpoint validation are outside both rates.

```sh
cargo build --release -p qwen4exp --example fitq-qwen4
target/release/examples/fitq-qwen4 --model "$MODEL" --threads 6 \
  --prompt-tokens 2052 --gen-tokens 9 --hash-rows on --streamed-hot-mib 512
```

| Run | Load s | Prefill tok/s | Decode tok/s | Prefill minor faults | Decode minor faults |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 baseline | 53.64 | 49.3416 | 0.9208 | 162,911 | 10,170 |
| B1 candidate | 58.59 | 71.8367 | 1.8769 | 230,827 | 15 |
| B2 candidate | 12.55 | 70.8692 | 1.9574 | 225,996 | 12 |
| A2 baseline | 12.74 | 65.7649 | 1.8503 | 214,438 | 6 |

All four runs had identical full-vocabulary logit hashes after prefill and at each of the eight decode steps. All produced the same nine IDs and reported zero scalar fallbacks. The prefill BLAKE3 was `f7db4d70b4bd265792467fc94b2bc2d64b966a4a4ec8b7a39d64cdf2e56de448`.

The candidate was faster in both measurements. Load times and A1 decode faults show substantial cache variability. Use the isolated measurements above to assess the kernel changes. The live rates describe this streamed workload only.
