# Phase 2 on Apple M4 Pro

Apple M4 Pro (12c, 48 GiB, macOS aarch64). Development measurements against [8c2c7f6](https://github.com/oxstack/oxe/commit/8c2c7f6f1e54015d0146d26759189a50a94b0b24). Keep the server's existing auto selection. None of the matrix modes qualified for strict inference. The throughput goals remain open.

## Nanbeige resident graph

The isolated `oxe-metal` example maps the packed weights once. One target command buffer covers all 44 logical layers for the 406-token prompt and one covers each eight-row verification round. DFlash2 drafting and feature ingestion run on the CPU. The prompt path projects only the last row through the vocabulary head and retains five feature taps. The graph capacity is 512 positions including verification scratch.

Four SIMD groups cooperate on a 64 × 64 output tile. They unpack 32 K values at a time into two shared tiles, use half or bfloat operands and accumulate 8 × 8 matrix products in float. The eight-lane verifier uses one SIMD group per 16 channels. The head retains the packed integer path. The canonical model exercises Q6_K and Q8_0. The separate FP16 identity test compares all 512 × 128 unpacked values per format with CPU dequantization, including Q4_K affine scales and minima. It allows 0.05% relative error plus 1e-6 absolute.

Medians of three unaudited runs per mode. [Raw timings and hashes](MOONSHOT-MTPLX-SLAYER-P2.json) include the server measurements.

| Prompt / verify | Prompt tok/s | Decode tok/s | Rounds | Top-1 | Max Δ | Mean KL | Mean cosine | ID SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CPU / integer | 154.63 | 39.49 | 8 | 65/65 | 0 | 0 | 1.00000000 | `058f21df53d9d09a9de2b41585538e06f9584156130ab4a32249067ab529b5fc` |
| FP16 / integer | 228.09 | 25.18 | 13 | 64/65 | 10.454 | 0.0191747 | 0.99823989 | `93cc692b2d18bccd8a7dec7cd4e2614d42ed4c1f34142ba2198c02f40a7a7bd5` |
| FP16 / FP16 | 227.27 | 21.33 | 19 | 63/65 | 7.2822 | 0.0133874 | 0.99886218 | `d16c4dfd5923c6d99e357075d1619d931cd9730413e59b7f96ab7b27dd6eb284` |
| BF16 / BF16 | 227.62 | 50.50 | 8 | 65/65 | 14.215 | 0.00718667 | 0.99127193 | `058f21df53d9d09a9de2b41585538e06f9584156130ab4a32249067ab529b5fc` |

FP16 prefill with integer verify was 4.98× faster at prompt ingestion than the earlier GPU path. BF16 retained the greedy IDs and changed the logits. Its 50.50 decode tok/s applies to this standalone graph only.

The phase 1 graph measured 45.81 prompt and 18.16 decode tok/s with GPU ingestion in a fresh rerun, with ID hash `d16c4dfd5923c6d99e357075d1619d931cd9730413e59b7f96ab7b27dd6eb284`. Its CPU-prefill control reached 181.78 and 39.43 respectively. Each baseline was one run. Graph prompt time includes feature ingestion. Decode counts 64 further IDs after the first prediction. Both exclude loading, pipeline creation and HTTP.

The audit compares CPU and GPU logits at the same prefix, feeding back the graph's accepted tokens even after divergence. Top-1 counts matching predictions across 65 positions. The maximum absolute difference includes the prompt prediction. KL is the mean natural-log divergence from CPU softmax to GPU softmax. Cosine is the mean similarity of the raw logit vectors. Greedy hashes cover 65 little-endian u32 token IDs. A matching token hash alone cannot establish strict equivalence. The audit intentionally exits unsuccessfully on logit or hidden-state divergence.

## Server

Both builds used release mode, the flash feature, eight workers, context 1024, one sequence, seven proposals and the [phase 1 offset prompt and request](MOONSHOT-MTPLX-SLAYER-M4.md). Each raw HTTP completion used a new process, previously accessed model files with uncontrolled OS page residency, zero cached tokens, temperature zero, ignore EOS and 65 predictions. Qwen4 used the prebuilt expert sidecar. The base row uses `OXE_METAL=off`. Each candidate mode has its own row. Timings exclude audit and process startup. RSS is process high-water memory. The table shows medians of three requests and the maximum RSS. Each model ran in base/auto/sme/on order, then in reverse order, then forward again. The first Qwen4 baseline was much slower than the subsequent requests. The process reported an 18.06 GiB CPU expert cache. Actual resident memory varied between runs. Small differences are inconclusive.

| Model | Prompt | Build / mode | Prompt tok/s | Decode tok/s | HTTP s | Peak GiB | Tokenization ms |
|---|---:|---|---:|---:|---:|---:|---:|
| Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M | 406 | base off | 155.71 | 42.23 | 4.155 | 5.008 | 0.068 |
| Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M | 406 | auto | 156.72 | 44.11 | 4.073 | 5.006 | 0.068 |
| Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M | 406 | sme | 72.95 | 43.13 | 7.070 | 5.006 | 0.068 |
| Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M | 406 | on | 152.43 | 43.34 | 4.186 | 5.017 | 0.065 |
| MiniCPM5-15B-A2.5B Q4_K_M + DSpark | 323 | base off | 391.73 | 115.10 | 1.397 | 10.115 | 0.026 |
| MiniCPM5-15B-A2.5B Q4_K_M + DSpark | 323 | auto | 401.53 | 115.62 | 1.374 | 10.094 | 0.027 |
| MiniCPM5-15B-A2.5B Q4_K_M + DSpark | 323 | sme | 180.80 | 116.67 | 2.339 | 10.095 | 0.031 |
| MiniCPM5-15B-A2.5B Q4_K_M + DSpark | 323 | on | 341.63 | 106.42 | 1.548 | 10.095 | 0.029 |
| Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 | 376 | base off | 214.13 | 62.31 | 2.758 | 17.473 | 0.030 |
| Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 | 376 | auto | 222.60 | 74.64 | 2.568 | 17.449 | 0.032 |
| Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 | 376 | sme | 176.99 | 70.27 | 3.058 | 17.385 | 0.028 |
| Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 | 376 | on | 206.81 | 68.04 | 2.718 | 17.327 | 0.028 |

After a separate Nanbeige auto request and two seconds of settling, the resident process accumulated 0.00 seconds of CPU time over five seconds at the resolution of `ps`. HTTP wall time includes the local client. Streaming, proxy and chat templating overhead were not isolated.

The strict audits used separate requests. All four configurations matched all 65 predictions and the SHA-256 of every prediction's complete little-endian f32 logit array for each model. This covers the specified greedy workload. It does not test sampling or prove exactness on other inputs.

| Model | ID SHA-256 | Logit SHA-256 |
|---|---|---|
| Nanbeige4.3 | `058f21df53d9d09a9de2b41585538e06f9584156130ab4a32249067ab529b5fc` | `f68a40e14854a2075cee4b1cab2c74ba7eab81196b4ef3bfd2fadf2ab56bd6c2` |
| MiniCPM5 | `d2982b3453cce10c3a1394455908bce7fc73819d5e6b8e9d6e8d1355003d4b7c` | `aed9ec6aa303339dc617a3bd21a5b35f118292acd0f11f265952500481303d7d` |
| Qwen4 | `05c68c5f5138253df42f1d97c6acb3f3b0b271e1c530e7b87305baffd8257fbf` | `33d0308834941348bdbcdba7aff3877afc65233d25de6d33a6b7b1d4da47f7f1` |

The first audited Qwen4 Metal submission paired gate and up for 60 padded rows. Its first SMOPA group had 76 rows. Both paths claim one 2048 → 512 expert at a time, use the sidecar's packed weights directly and scatter only real routed rows after success. Contending workers retain the CPU implementation. The Metal buffers borrow page-aligned views for the duration of each command. The full Qwen4 model is not pinned in Metal. GDN and QSA remain on CPU.

MiniCPM5 logged a four-panel dense submission, eight routed down panels and verify and decode submissions. The shared gate/up helper also supports eligible multi-lane fused experts. The first expert log alone does not establish how many fused gate/up calls succeeded. Separate 9- and 33-row tests verified both Q4_K and Q6_K paired outputs bitwise against GEMV in Metal and SMOPA modes.

The forced SMOPA path reserves one 64-column prefix per eligible dense projection, splits packed activations at 128-row boundaries and publishes results only after success. MiniCPM5 and Nanbeige reported first groups of 320 and 404 rows respectively. The earlier 4.89× speedup concerned already-packed int8 panels. GGUF unpacking, scale restoration and worker synchronization affect the actual request.

## Ideogram

The 1024 × 2048 × 1024 projection uses seven repetitions per requested worker count. The two production-size block runs per mode use eight requested workers, 4608 hidden channels, 18 heads and a 12288-wide feed-forward layer. Each row count ran once per mode including synthetic weight generation, packing, attention and residual operations. The accelerated CPU graph uses the same approximation settings in every mode. The `sme` setting limits eligible wide projections to one streaming owner.

| Mode | Projection 1 worker ms | 8 workers ms | 12 workers ms | Block 1152 rows s | Block 4224 rows s |
|---|---:|---:|---:|---:|---:|
| off | 10.701 | 1.827 | 4.536 | 0.7141 | 4.0634 |
| auto | 2.780 | 1.845 | 4.225 | 0.7001 | 3.8242 |
| sme | 2.779 | 2.779 | 2.777 | 0.8540 | 4.5062 |

The one-worker projection sped up 3.85×. The full block with auto dispatch was 1.02× and 1.06× faster than off in these runs. The single-owner experiment lost at both lengths. The projection test checks every output bit against SMMLA. Only the three printed sample values were compared for each block and matched across modes.

The projection test includes packing and output extraction. The block uses synthetic weights because no image checkpoint was supplied. Neither test measures whole-image latency or quality. FLUX.2 VAE dispatch is unchanged.

## Reproduction

Use Rust 1.100.1 and set `OXF_GGML_PROD` to the matching production ggml build for the flash server and workspace tests.

```sh
cargo build --locked --release -p server --features flash --bin oxe-server
cargo build --locked --release -p oxe-metal --example metal_graph
graph=target/release/examples/metal_graph
model="$HOME/models/Nanbeige4.3-3B-Q6_K.gguf"
draft="$HOME/models/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
"$graph" "$model" "$draft"
for mode in gpu-prefill gpu-matrix gpu-bf16; do
  "$graph" "$model" "$draft" "$mode"
  OXE_TRIPLE_AUDIT=1 "$graph" "$model" "$draft" "$mode"
done
cargo test --locked -p kernels-sys --lib matrix_unpack -- --ignored
for mode in on sme; do
  OXE_METAL=$mode cargo test --locked -p kernels-sys --lib expert_pair_tail -- --ignored
done
cargo build --locked --release -p image-npu --bin ideogram-block
for mode in off auto sme; do
  OXE_METAL=$mode OXE_IMAGE_VULKAN=off target/release/ideogram-block asm
  OXE_METAL=$mode cargo test --locked --release -p image-dit --lib apple_wide -- --ignored --nocapture
done
```

## Validation scope

On macOS ARM64 the workspace suite passed 1,586 tests with 114 ignored during development. The final paired-expert tail test, matrix unpack test and Metal targets were also run separately. Formatting, the environment inventory and strict workspace Clippy excluding qwen4exp passed. The build scripts reported optional Vulkan shader fallbacks. Linux ARM64 validation cross-linked the default CLI and server as AArch64 ELF binaries using Clang, Zig's GNU/Linux sysroot and libc++. Linux execution and the optional Linux flash build remain untested.
