# Apple M4 Pro sampled decoding and Nano GDP prefill

20 December 2026 · macOS 27.3 · 12 CPU cores · 16 GPU cores · 48 GiB unified memory · Rust 1.100.1

[Measurement data](M4-TOPK-GDP-WY.json) includes token hashes, timings, release binary hashes and the Nano differential checks. These are development measurements on one machine. No model downloads were needed.

## Qwen4-35B-A3B UD-Q4_K_S

The [seven-workload harness](../../tools/lab/m4-night/topk.py) uses the M3 server runner with local APFS clones of the GGUF shards and R4 sidecar. Build the baseline at b0dcb60f and the trial at 54285adb with `cargo build --locked --release -p server --features flash --bin oxe-server`. Run `python3 tools/lab/m4-night/topk.py BASE TRIAL FIRST_SHARD OUTPUT_DIR` from the repository root with the v0.5.18 fixture tag available.

Each arm gets a fresh process and isolated cache, 21,504 context, reasoning off, strict mode, built-in MTP at depth three and all experts resident. Only the warm edit reuses a prompt. The sampled request uses seed 42, temperature 0.6 and repeat penalty 1. The first two rates measure whole-prompt prefill and the rest measure decode. One paired run in baseline-first order cannot separate small changes from run variance.

| Workload | Prompt | Output | Baseline tok/s | OXE_METAL_TOPK=1 tok/s | Change |
|---|---:|---:|---:|---:|---:|
| 4k | 4096 | 64 | 677.89 | 676.31 | -0.23% |
| 16k | 16384 | 64 | 686.94 | 673.04 | -2.02% |
| prose | 44 | 128 | 69.32 | 68.69 | -0.91% |
| code | 53 | 160 | 74.03 | 74.82 | +1.07% |
| edit | 985 | 192 | 115.80 | 108.65 | -6.18% |
| warm | 985 | 192 | 145.62 | 145.35 | -0.19% |
| sample | 44 | 48 | 71.56 | 78.43 | +9.60% |

The trial matched all 848 generated IDs. Sampled decode improved 9.60%, but five other measurements declined, including cold edit at −6.18%. The zero-regression gate failed, so the filter stays opt-in. The server logged a top-64 dispatch on five verification lanes.

A separate plain-decode check used the same prose input, seed and temperature with `--spec-type none`. All 160 IDs matched with k = 40 (48 tokens) and k = 1, 8, 16, 20, 32, 64 and 65 (16 tokens each). The trial logged a single-lane top-64 dispatch. The k = 65 case exercises fallback.

The GPU first ranks 256 stripes and then merges the lists. For the default top-40 request the graph returns 64 pairs per lane, 512 bytes versus 993,280 bytes for a dense FP32 row. These are logical payloads on unified memory. The full head still runs and GPU logits remain available for replay. The sampler uses the requested cutoff, top-p, min-p and temperature in the original order. Adjusted logits, tracing, probabilities and unsupported cutoffs retain the full path. The optimization targets plain sampling and point-proposal verification. Stochastic proposals retain their original rejection sampler.

## Nano-95B GDP scan

The test runs the 24-head, 128-key, 64-value recurrence for one layer on generated FP32 inputs. It includes all three ordered updates per token, with decay once per token. The kernel uses eight-token chunks and a triangular solve. Timings include gate packing, Metal submission, synchronization and state/output copies. They exclude convolution, surrounding projections and model loading. These are scan timings only.

Each figure is the median of three runs. Each run takes the median of seven timings after a warmup, alternates CPU and GPU order and restores the same initial state before timing. CPU uses the production FP32 scan with 12 Rayon workers.

| Tokens | CPU ms | Metal ms | CPU / Metal |
|---:|---:|---:|---:|
| 64 | 0.6662 | 2.0142 | 0.331× |
| 256 | 2.6086 | 2.9728 | 0.877× |
| 1024 | 11.3159 | 8.5719 | 1.320× |
| 4096 | 38.9398 | 29.6766 | 1.312× |

With `OXE_NEMO_METAL=auto` or `on`, committed Nano prefill uses WY at exactly 1,024 and 4,096 rows. Other widths stay on CPU. The Metal backend remains opt-in. State identifiers and fingerprints distinguish this arithmetic from the earlier Metal path.

The differential checks cover outputs and final states for T = 1, 9, 16, 64, 256, 1,024 and 4,096 from both zero and seeded state. Maximum absolute error was 3.58e-7 and minimum cosine exceeded 0.999999999999. Reordering the recurrence changes low bits. The test verifies the requested FP32 tolerance and makes no claim about full-model Nano token parity.

```sh
OXE_NEMO_METAL=on OXE_NEMO_METAL_OXMX4Z=1 cargo test --release --locked -p nemoexp --lib metal::tests -- --include-ignored --test-threads=1 --nocapture
```
