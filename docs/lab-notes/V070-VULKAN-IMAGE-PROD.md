# v0.7.0 image Vulkan preview

Measured on Apple M2 (4P+4E, 16 GiB unified RAM, Linux aarch64, Mesa Borealis Vulkan 1.4). The ICD reports 1.4.363. These are local release builds with eight CPU threads and deterministic synthetic inputs. No downloaded checkpoint, prompt, sampler loop, PNG encoding or HTTP time is included. Adreno X1-85 remains unmeasured.

## Selection and fallback

The image crates enable the `oxe-gpu` image feature. Build with `glslangValidator` on PATH to embed the shaders. Missing shader builds fall back individually. The runtime loads Vulkan dynamically and needs a hardware Vulkan 1.2 compute queue with coherent mapped storage. DiT also needs FP16 arithmetic and storage. The cooperative kernel checks the extension, compute stage, subgroup size 32 and exact 8×8×8 FP16 input and FP32 accumulator/result properties. Other FP16 devices use a 4×4 per-invocation tile. A failed submission discards the result and leaves CPU computation available.

* `OXE_IMAGE_VULKAN=auto` is the default. It tries direct FP32 decoder convolutions and accelerated Ideogram projections in fast and turbo. Explicit NPU projections take precedence.
* `on` also opts the reference DiT graph into FP16 rounding. Its output can differ from strict CPU.
* `off` bypasses image Vulkan. The CPU projection and convolution arithmetic remain unchanged. Large direct decodes use the same stripe storage policy in all three settings.

## FLUX.2 decoder

The comparison uses the NHWC direct FP32 decoder, CPU first and then Vulkan on the same decoder with CPU weight packs available. Times include unpatching, mid attention, all residual and upsampling levels, global normalization and final planar output. The miniature case forces disk stripes for correctness. The two larger cases use widths 512, 512, 256 and 128 with three blocks per level, 32 normalization groups and 128 latent channels. The CPU retains folded upsampling, shortcuts, attention, normalization and the final three-channel projection. The test checks every float and every byte from the production RGB conversion.

| Output | CPU | Vulkan | CPU / Vulkan | GPU convolutions | Max float difference | Max RGB difference |
|---|---:|---:|---:|---:|---:|---:|
| 64² miniature, forced disk stripes for Vulkan | 3.94 ms | 159.26 ms | 0.025× | 42 | 0 | 0 LSB |
| 512² | 5.518 s | 3.617 s | 1.53× | 104 | 0 | 0 LSB |
| 1024² | 30.068 s | 21.470 s | 1.40× | 486 | 0 | 0 LSB |

These single runs measure the full decoder. The earlier 2.18× result applied to one convolution. Each successful call above can dispatch multiple GPU bands. The miniature deliberately exercises a storage path that ordinary small requests skip. Sampled VmHWM reached 2.07 GiB across the combined comparison process, including both sets of results. All reported memory peaks sample Linux process VmHWM every 50 ms and exclude unmapped driver allocations and filesystem cache.

### Large frames

The base branch admits 18 GiB for a 4096² decode. One full 128-channel FP32 plane alone takes 8 GiB. Above 2,097,152 output pixels the direct FLUX.2 path now keeps post-first-level feature planes in anonymous files in the user cache directory. It rejects tmpfs and ramfs scratch on Linux and propagates I/O failures. Provision up to **24 GiB of free disk** for three simultaneous final-level planes. Multiple passes write substantially more than this. This trades SSD traffic for lower process memory.

Each 16-row stripe uses actual neighbouring pixels. The decoder derives the GroupNorm coefficients from all rows in original order before applying them to any stripe. The GPU stages at most 32 MiB per activation plane plus weights and a small header. Attention drops its normalized input and the original key and value arrays as packed replacements become available. At 4096² with 512 mid channels each mid plane takes 512 MiB and five such planes can coexist. The 4 GiB decode budget is an estimate. The Images API accounts for GPU scratch separately and also budgets the other stages. No full 4096² peak RSS or latency claim is made.

The 4096×38 halo test upsamples a 2048×19×256 input and runs the 256-to-128 residual transition with a shortcut. All stripes matched the in-memory CPU path exactly. Sampled process VmHWM reached 431 MiB including the reference. This short strip exercises both halo boundaries and the final partial stripe.

## Ideogram 4.6 block

The benchmark runs one entire production-shape block with D=4608, F=12288, 18 heads and synthetic positions. The lengths include a 128-row allowance above 1024 and 4096 rows. It includes synthetic weight generation, host conversion, device setup and copies, CPU attention, modulation, activations, normalization and both residual adds. CPU and Vulkan use the same attention policy. The error is measured on the full block output against the reference CPU result.

| L | Reference CPU | Vulkan on | CPU / Vulkan | Relative L2 error | Max absolute error |
|---:|---:|---:|---:|---:|---:|
| 1152 | 10.358 s | 1.570 s | 6.60× | 0.4705% | 0.05620 |
| 4224 | 43.391 s | 9.529 s | 4.55× | 0.4365% | 0.04388 |

The combined comparison process reached 1.11 GiB sampled VmHWM. These are single runs on a synthetic block. FP16 rounding makes this an approximate path. A full generation quality assessment requires a checkpoint.

The existing accelerated eight-core CPU implementation is a closer baseline for automatic dispatch. The separate `ideogram-block asm` run uses the accelerated graph at full length, with the same attention settings in both cases.

| L | Accelerated CPU, off | Vulkan auto | CPU / Vulkan |
|---:|---:|---:|---:|
| 1152 | 1.7547 s | 1.6811 s | 1.044× |
| 4224 | 10.2977 s | 10.0750 s | 1.022× |

These small differences may be within run-to-run variation. The larger reference CPU ratios above should not be used to forecast a fast or turbo sampling speedup.

Native GGUF rows can be Q4_K or Q8_0. The packed shaders decode weights at the point of use. The loader accepts a single GGUF with the graph's tensor names and GGML dimensions or the existing SafeTensors path. Separate Q, K and V tensors use the existing concatenation path. The timing table uses generated dense weights. Separate 256×256 identity projections against 32 packed output rows verified every decoded element on both cooperative and tiled shaders, including high scale bits, minima and signed bytes.

## Kernel throughput

A 1152×4608 by 4608×4608 projection used FP16 operands and FP32 accumulation. The test warms each pipeline once, then averages five fence-completed dispatches on resident buffers. It verifies every output and counts two operations per multiply-add. Setup, uploads and readback copies are excluded.

| Kernel | Mean dispatch | TFLOP/s |
|---|---:|---:|
| Tiled fallback | 65.03 ms | 0.752 |
| Cooperative 8×8×8, 32×32 output per subgroup | 37.93 ms | 1.290 |

Cooperative matrices were 1.71× faster here. They did **not** exceed the earlier 1.51 TFLOP/s prototype figure. The earlier half-accumulator result is a different arithmetic path.

## Reproduction

Run from the checkout with the Vulkan ICD active. Hardware tests are ignored by ordinary CPU CI. The measurements used Rust 1.99.1 and glslang 16.6.0.

```sh
cargo test --release --locked -p oxe-gpu --features image --lib -- --ignored --nocapture
cargo test --release --locked -p image-vae --lib wide_halos -- --ignored --nocapture
cargo test --release --locked -p image-vae --lib vulkan_decode_parity -- --ignored --nocapture
OXE_IMAGE_VULKAN=on cargo test --release --locked -p image-dit --lib vulkan_block_parity -- --ignored --nocapture
cargo build --release --locked -p image-npu --bin ideogram-block
OXE_IMAGE_VULKAN=off target/release/ideogram-block asm
OXE_IMAGE_VULKAN=auto target/release/ideogram-block asm
VK_DRIVER_FILES=/dev/null OXE_IMAGE_VULKAN=on cargo test --release --locked -p image-dit --lib wide_projection_fallback
```
