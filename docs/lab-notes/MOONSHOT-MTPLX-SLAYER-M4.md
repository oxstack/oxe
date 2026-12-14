# Apple M4 Pro SME2 and single-command-buffer Metal qualification

Apple M4 Pro (12c, 48 GiB, macOS aarch64), release builds. The CPU server remains the fastest validated option here. None of the three paired HTTP medians improved. The Metal prototype completed full Nanbeige verification with bitwise agreement after CPU prefill. GPU prompt ingestion still fails parity. These are development measurements.

## Paired server results

Base is [96fbc6b](https://github.com/oxstack/oxe/commit/96fbc6bd8ac6745306fd206208f0251622c5a7d1). Candidate includes the Darwin Qwen4 port and SME2 router and panel assembly. Both use `OXE_METAL=auto`. The later standalone graph, quantized panel probes and forced image paths are outside this comparison. The [raw runs](MOONSHOT-MTPLX-SLAYER-M4.json) label the builds `base` and `auto`. Each cell reads base → candidate.

| Target and draft | Prompt tokens | Whole prompt tok/s | Decode tok/s | HTTP wall s | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M + DSpark | 323 | 441.16 → 440.99 | 128.03 → 126.21 | 1.248 → 1.256 | 10.102 → 10.100 |
| Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M | 406 | 167.12 → 166.14 | 46.27 → 46.16 | 3.856 → 3.872 | 5.006 → 5.007 |
| Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 | 376 | 238.96 → 233.40 | 82.49 → 79.69 | 2.372 → 2.436 | 18.212 → 18.212 |

Three alternating pairs per model, medians except maximum process RSS. A build overlapped the last Qwen pair, so the difference is inconclusive. Each request used a fresh server with warm files, no reused prompt tokens, eight workers, context 1024, one sequence and seven draft tokens. Qwen used the prewarmed expert sidecar. The [prior protocol](MOONSHOT-MACOS-METAL-SME.md) supplies the setup. POST a raw completion with temperature zero, 65 predictions, ignore EOS, return tokens and disable prompt caching. Construct the prompt with Python.

```python
prompt = ''.join(f'pub fn offset_{i}(x: i32) -> i32 {{\n    x + {i}\n}}\n\n' for i in range(14))
prompt += 'pub fn offset_14(x: i32) -> i32 {\n'
```

Each build also ran once per model with `OXE_TRIPLE_AUDIT=1`, excluded from timing. Within each model all eight runs had the same SHA-256 of little-endian u32 IDs (65/65 top-1). The paired little-endian f32 prediction hashes matched across builds. Full hashes are in the JSON. Hash equality covers these trajectories, without individual coverage of every assembly entry or sampled decoding.

The [clean-room audit](MTPLX-CROSS-SILICON-AUDIT.md) records [MTPLX 3.0.0](https://github.com/youssofal/MTPLX/blob/18332ba9f6e8b0f903df3a736da5b523e6582efb/README.md#L17-L31) at 203.4 decode tok/s on M5 Max 128 GB, Qwen4-35B-A3B Bare Speed BF16, uncapped coding with native sampling. Hardware, quantization, sampling and prompt differ here. No local llama-bench or llama-cli was available. This experiment establishes no win over MTPLX.

## CPU kernels

The Mach-O leaves in `oxe_sme2_m4.S` use a 512-bit streaming vector length, ZA0–ZA3, multi-vector LD1W, FMOPA and SMOPA. Streaming boundaries are shared with the ACLE wrappers or explicit in the quantized tile. The following single-process probes include extraction and the tested scaling order.

* Forty 32 × 128 × 4096 int8 panels, chunk 256, FMA order took 3.172 ms with SMMLA and 0.648 ms with SME (2.07 effective TOPS counting two operations per MAC). Separate multiply/add took 11.390 and 2.971 ms. The ten-call 256 × 160 × 2048 router probe measured 47.974 ms NEON and 1.909 ms FMOPA. These are probe totals.
* Q4_K, Q6_K and Q8_0 projection probes (K=2048, N=1024) matched bitwise at 4, 16 and 128 rows. At 128 rows SME took 36.65, 47.18 and 19.46 ms against CPU 1.99, 2.53 and 1.62 ms respectively. Packing and partial-sum handling dominate. These remain qualification paths. Auto retains the existing eligible wide router and int8 SME dispatch.
* Darwin now assembles the Qwen4 Wave 4/8/9/11 paths alongside Wave 6, with symbol checks. The native LUT4 on/off fixture produced SHA-256 `ad6ed4a92386c0c348153ca16cf35923fae8e48f6bdd3b9f251ebe0a3f1413e3`. Seven assembly sources yielded identical ELF and Mach-O instruction bytes in the tested configurations. The nested Wave 11 repetition required expansion for Clang, so the Wave 8-enabled variant used the expanded ELF source as its oracle. Native tests covered R4 GEMV and GEMM4 against vector dots, IQ4_XS decode and prefill, both low-rank geometries, Wave 9 expert outputs, fused GDN and QSA. The separate Linux-only Tsunami D harness depends on ELF weak symbols and did not compile on Darwin. Qwen4 still uses NEON for its dedicated GDN and QSA paths.

## Resident Metal graph

The standalone `oxe-metal` example accepts the tested Nanbeige geometry, 512 context positions and 1, 4 or 8 target rows. A shared no-copy weight mapping feeds both passes through 22 blocks. One command buffer covers embeddings, normalization, packed Q6_K/Q8_0 projections, rotary transforms, resident quantized KV, causal grouped-query attention, residuals, SwiGLU, loop normalization, output head and argmax. The CPU provides invariant rotary coefficients. Target features and IDs become visible after a single wait. Only accepted positions advance the cache cursor. The CPU can search committed suffix history during GPU execution. Every proposed ID still requires target verification.

| Target command | Mean ms | Target rows/s | Logical weight GB/s |
|---|---:|---:|---:|
| 1 row | 54.204 | 18.45 | 107.20 |
| 4 rows | 99.092 | 40.37 | 58.64 |
| 8 rows | 159.990 | 50.00 | 36.32 |

Sixteen warm commands per width, including submission, completion and argmax readback. Logical GB/s counts each layer tensor twice across the two loops, the output norm twice and the head once per command, divided by elapsed seconds and 10⁹. It excludes embedding and KV traffic. This measures useful weight throughput. Physical DRAM traffic was not instrumented.

* Teacher-forcing IDs 1024 through 1087 matched serial CPU, single-row GPU, four-row GPU and eight-row GPU on 64/64 top-1, 10,633,216 logits and all 44 hidden outputs per row. Max absolute difference and ULP difference were zero. Logit SHA-256 was `33c2214fd3452e8ae425afe95ca9ab8055eee1cdfd7bed26bf4206cc52638ffc`.
* CPU prompt ingestion, a single KV handoff phase and CPU DFlash2 with Metal verification produced **165.78 prompt tok/s and 39.42 decode tok/s** (three runs, prompt 166.63/165.78/163.70, decode 39.10/39.60/39.42). This example times 406 tokens through the first prediction, then 64 more predictions over eight commands, without HTTP. CPU replay matched 65/65 top-1 including the CPU anchor, all committed decode logits and all captured decode layers, zero differing bits and max absolute error zero. Combined logit SHA-256 was `f68a40e14854a2075cee4b1cab2c74ba7eab81196b4ef3bfd2fadf2ab56bd6c2`, ID SHA-256 `058f21df53d9d09a9de2b41585538e06f9584156130ab4a32249067ab529b5fc`.
* Optional suffix lookup during GPU work matched the same audited trajectory. Three copied proposals raised the command count to ten and reduced median decode to 32.27 tok/s (32.46/32.27/31.91). This experiment overlaps suffix queries only.
* GPU prompt ingestion using the decode kernels reached 45.95 prompt and 18.25 decode tok/s in one negative control. ID SHA-256 `d16c4dfd5923c6d99e357075d1619d931cd9730413e59b7f96ab7b27dd6eb284` **failed parity**. Keep this path isolated. Matching activation rounding, rotary arithmetic and 256-position attention partial sums was necessary for decode parity. Prompt equivalence remains unresolved.

## Reproduction and limits

```sh
cargo test --release --locked -p int8-gemm --lib smopa_panel -- --nocapture
cargo test --release --locked -p kernels-sys --lib router_fmopa -- --ignored --nocapture
cargo test --release --locked -p kernels-sys --lib metal_projections -- --ignored --nocapture
CC=clang bash crates/qwen4exp/tests/lut4_ab.sh native 2
cargo test --release --locked -p oxe-gpu --features image --lib image_parity -- --ignored --nocapture
cargo build --release --locked -p oxe-metal --example metal_graph
graph=target/release/examples/metal_graph
target="$HOME/models/Nanbeige4.3-3B-Q6_K.gguf"
draft="$HOME/models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
"$graph" "$target"
OXE_TRIPLE_AUDIT=1 "$graph" "$target" "$draft"
"$graph" "$target" "$draft"
"$graph" "$target" "$draft" overlap
"$graph" "$target" "$draft" gpu-prefill
```

Forced Metal image probes cover an NHWC 3×3 FLUX.2 VAE convolution and an accelerated Ideogram-4.6-dev float projection using SIMD-group matrices. The small VAE fixture matched bitwise. The matrix fixture had zero measured error with a tolerance of 1e-4. Neither validates whole-image output. Matrix reassociation remains confined to accelerated mode.

Linux ARM64 keeps its ELF entry points and dispatch. Reuse the panel layout and reduction-order tests when evaluating other CPUs. The M4 streaming vector length, available matrix units and memory timings cannot predict Snapdragon performance. Linux validation here is cross-compilation and instruction comparison only.

The graph lacks MiniCPM5 expert routing, Q4_K affine panels, Qwen4 recurrent and sparse attention layers, sampled verification, full image graphs and server integration. It does not implement WorkspaceSAM v2 or Horizon tree preparation. There is no new per-model automatic selector. The measured GPU paths remain experimental.

## Build checks

The native workspace run reported 1,586 passed, 113 ignored and zero failures. The Qwen4 and Metal packages were checked again after graph development, with separate release runs for hardware probes. Formatting, environment documentation and the SDK scan passed. Strict workspace Clippy excluding qwen4exp passed with Rust 1.100.1. The older 1.99 toolchain flags existing range loops in image code. Optional Vulkan shader build messages on Darwin indicate fallback. The Linux aarch64 check covered the CLI, server and platform-gated Metal crate. Full Linux linking and hardware tests remain outstanding.
