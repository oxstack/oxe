# Apple Silicon ANE promotion trial

15 December 2026 · M4 Pro · v0.7.2 preview

**Keep CPU drafting as the default.** Persistent IOSurface buffers improved the existing ANE path on three of five wall medians. Against CPU drafting they won only warm edit, saving 78 ms. They added 118 ms on 6K and 306 ms on code. Overlapping CPU coefficient preparation lost to CPU drafting on every wall median. Neither experiment ships. `OXE_ANE=auto` remains unqualified.

## Three-pass results

Cells show median wall milliseconds / median decode tokens per second. Peak RSS is the largest server process high-water mark across passes. Load is median draft initialization, measured separately.

| Request | CPU | Existing ANE | Surface | Overlap |
|---|---:|---:|---:|---:|
| 6K | 9602 / 61.9 | 10059 / 46.6 | 9720 / 58.8 | 10007 / 46.6 |
| Prose | 2444 / 59.0 | 2564 / 57.9 | 2604 / 55.1 | 2637 / 55.0 |
| Code | 2588 / 70.3 | 2855 / 62.6 | 2894 / 63.5 | 3156 / 60.2 |
| Cold edit | 3033 / 147.4 | 3069 / 144.6 | 3063 / 151.6 | 3400 / 136.9 |
| Warm edit | 1118 / 172.1 | 1094 / 175.9 | 1041 / 185.0 | 1131 / 170.2 |
| Peak RSS (GiB) | 21.37 | 21.67 | 21.21 | 20.98 |
| Load (ms) | 423 | 3100 | 3063 | 3166 |

Every speculative arm matched **15/15** plain response hashes. All five arms measured 0.0% idle CPU over five seconds after the final pass, at the resolution of process CPU time. Median HTTP wall minus prompt and decode ranged from 1.22 to 1.42 ms across arms. This includes local nonstreaming chat and excludes proxy and SSE. Server RSS excludes separate system services. Warm edits reused all 985 prompt tokens in every arm. Three observations per case give limited precision, especially for small differences.

## Qwen4 experiment

Apple M4 Pro, 48 GiB, macOS 27.2.1 (26B131), Rust 1.100.1, Apple M1 code generation. The starting point was [850f720](https://github.com/oxstack/oxe/commit/850f720). The [Qwen receipt](V072-MACOS-ANE-DEFAULT-ON.json) records the order, per-request hashes and timings, peak process RSS and a final-pass idle sample. The first plain reference ran on the unmodified build during lab compilation. All timed speculative arms and the remaining plain references used one release server with production ggml, the flash feature and debug info disabled.

Each pass used a fresh server per arm, Metal auto, Qwen4-35B-A3B UD-Q4_K_S, a 16,384-token context, ubatch 2,048, one sequence and full expert prewarm. The draft arms used depth seven and the BF16-source DFlash2 with CPU Q4_K fallback. The plain arm disabled speculation. The arms were interleaved across three passes. No server startup or model preparation time is included in HTTP wall time.

Replay the [Wave 6B requests](V070-APPLE-M4-PRO-VS-LLAMACPP.json) with the strict body in [tiers.py](../../tools/lab/macos/tiers.py). Use the matching qwen-plain or qwen-spec launch arguments, with Metal auto for both. At temperature zero, generate 64, 128, 160, 192 and 192 tokens. Only the second edit enables prompt caching. The 6K case renders to **5,548 tokens**. Time the localhost nonstreaming call through JSON decoding and hash the UTF-8 assistant content. Check each speculative result against plain on the same pass. These are greedy checks on a single backend. They do not qualify sampling, cross-backend logits or general cache isolation.

- **CPU** uses the existing CPU draft.
- **Existing ANE** (old in JSON) uses the existing five W8 MIL programs with gate, up, SiLU, multiply and down in each prediction.
- **Surface** binds persistent IOSurface-backed FP16 CVPixelBuffers to the input and output MLMultiArrays through Core ML output backings. The lab checks output pixel buffer identity and uses the physical channel stride. The CPU still converts token-major FP32 to channel-major FP16 and back. This measures backing reuse. It cannot establish zero copies or allocations inside Core ML.
- **Overlap** adds parallel work on the existing draft pool. While worker zero predicts, other workers prepare current and previous row coefficients for the FFN post-convolution in idle gate/up scratch. The existing barrier joins them before residual addition. No extra polling thread was introduced.

Each layer consumes the previous layer's post-convolution residual, runs attention against changing KV and computes the next FFN input. Chaining only the five FFNs would omit these operations. All three ANE arms therefore use five predictions per full block. The lab checks all five first-prediction markers and rejects layer failures. Core ML compute-plan preference does not prove hardware scheduling for each invocation.

## Image projections

No local Klein or Ideogram checkpoint was found. The [projection receipt](V072-MACOS-ANE-IMAGES.json) covers synthetic W8 filters at the Klein attention output and Ideogram Qwen3 gate/up dimensions. It contains no generated images. Each pass runs both commands on the same Mac.

```sh
examples/ane_probe/run.sh --images
cargo +1.100.1 test --release --locked -p oxe-ane --lib image_projections -- --ignored --nocapture
```

The [scout](V072-APPLE-ANE-SCOUT.md) compares Core ML CPUOnly, resident Metal Q8 and Core ML CPUAndNeuralEngine. It checks every output against Accelerate FP32 SGEMM. The separate oxe-ane test uses the production MIL emitter, requires ANE convolution preference and measures the FP32 conversion and prediction path together. It samples 32 output channels spanning each row against independent FP32 dot products. Both checks require cosine above 0.999. The inputs and weights are exactly representable at the chosen scales. This does not measure the error of requantizing checkpoint weights.

### Prepared projection versus full bridge

All values are milliseconds. Each warm value is the median of three pass medians with 11 measured calls per pass. The first three columns use the scout's prepared buffers. The last three use the separate MIL run with host input and output. Setup covers building the MIL model from FP16 filters, loading it and checking placement. It excludes checkpoint reading and the first prediction.

| M × K × N | Scout CPU | Scout Metal | Scout ANE | Original bridge | Final bridge | Final setup |
|---|---:|---:|---:|---:|---:|---:|
| 256 × 3072 × 3072 | 2.064 | 1.146 | 0.797 | 1.054 | 1.058 | 139 |
| 256 × 4096 × 12288 | 9.870 | 4.736 | 2.606 | 6.478 | 6.615 | 641 |
| 512 × 3072 × 3072 | 3.975 | 1.878 | 1.584 | 2.520 | 2.348 | 132 |
| 512 × 4096 × 12288 | 18.383 | 9.260 | 4.671 | 10.795 | 9.440 | 632 |
| 1024 × 3072 × 3072 | 9.983 | 3.649 | 3.225 | 4.703 | 4.539 | 132 |
| 1024 × 4096 × 12288 | 78.520 | 18.280 | 9.002 | 20.029 | 17.569 | 638 |

The final bridge transposes 4×4 FP16 tiles in NEON registers within 16-row blocks and checks the maximum unsigned magnitude for nonfinite values. The first trial at 256 rows regressed on the smaller matrix, so both 256-row controls here use the original loop. The four changed shapes improved by 3.5–12.6%. The eight-row draft is unaffected. All sampled cosines exceeded 0.9999998 and were identical between bridge builds.

For the bridge comparison, build the same live test with the original and final `coreml.mm`. Alternate original/final, final/original, original/final. The JSON records these runs under `bridge`. The earlier `scout_passes` include separate original MIL measurements with different framework cache warmth. At 1024 × 4096 × 12288 those earlier loads took a median 1.26 s. Neither series guarantees a cold compile.

**Keep image routing opt-in.** Prepared ANE was 2.03× as fast as Metal on the largest gate/up projection. The full bridge saved just 0.71 ms against that Metal timing before setup. The current approximate encoder prepares and releases a program per projection, so even the later 638 ms setup outweighs that saving. Klein also lost to Metal at 512 and 1024 rows with conversion included. No end-to-end render, visual comparison, image hash or automatic DiT route is claimed.
