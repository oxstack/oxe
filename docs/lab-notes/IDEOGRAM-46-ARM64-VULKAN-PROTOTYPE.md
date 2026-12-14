# Ideogram 4.6 class kernels on Apple M2

14 December 2026 · Apple M2 (8c: 4P+4E, 16 GiB unified RAM, Linux aarch64, Mesa Borealis Vulkan 1.4) · oxe base `4006d7d5212a7f4335f9ad47ce38f7f19e7f8704`

**Use all eight cores for wide matrices on this M2.** At K=N=3072, M=4096, Q8_0 rose from 0.972 to 1.268 TOPS. The new SMMLA tile delivered 1.875 TOPS against 1.819 for the existing raw tile. That small lead reversed at the model width of 4608, where the existing kernel reached 1.968 against 1.767 TOPS. Keep the existing image tile. A fast raw dot does not establish a faster scaled GEMM.

**Test a CPU transformer with GPU VAE first.** The D=256 CPU attention driver beat the subgroup shader at both lengths. On GPU, changing from one invocation to one subgroup per query brought D=128 attention at 4096 from 357.9 to 25.1 ms per head, about 14.3×. At 1024², the new CPU convolution assembly reduced one layer from 2576 to 781 ms. Vulkan took 358 ms, another 2.18× faster. CPU packing and device handoff are outside these comparisons.

Only the individual kernels ran on silicon. The image times are modeled. No checkpoint was loaded. All prototypes stay in [tools/lab/dit46](../../tools/lab/dit46). Strict mode, KV handling and production dispatch are unchanged.

## Existing paths and gaps

| Path | Reusable work | What this experiment adds |
|---|---|---|
| [kernels-sys](../../crates/kernels-sys/src/lib.rs), [prefill tiles](../../crates/kernels-sys/csrc/oxe_pf_tiles.inc) | `gemm_tile_raw` exposes multi-token Q4_K, Q6_K and Q8_0 kernels including scale and bias work where applicable. Wave 11 targets prefill. | Call the C entries on wide matrices, with dynamic OpenMP scheduling of 64 × 128 panels. |
| [oxe_ops.cpp](../../crates/kernels-sys/csrc/oxe_ops.cpp), [ISA probes](../../crates/kernels-sys/csrc/oxe_isa_roof.cpp) | FP16 tiles including FP32 accumulation, BF16 dots and an experimental 8 × 8 BFMMLA probe. | Standalone strided-output SMMLA and BFMMLA assembly. No native wide FP8 GEMM found in these paths. FP8 needs conversion or a separate kernel. |
| [int8-gemm](../../crates/int8-gemm/src/lib.rs), [image-dit](../../crates/image-dit/src/attn_float.rs) | Packed 8 × 8 SMMLA, chunk scaling, SDOT probe, non-causal integer and floating attention. | Compare raw integer kernels and reuse FP32 QK, softmax and PV in a one-head driver. The existing FLUX block differs from Ideogram. |
| [Vulkan attention](../../crates/model/src/vk_attn.rs), [dense shader](../../crates/gpu/src/dense.comp) | Causal D=128 GQA with F16 or Q8 KV and FP32 accumulation, plus a separate quantized prefill shader. | Full unmasked single-segment attention, D=128 and 256, FP16 and FP32 GEMM, modulation and convolution shaders. |
| [image-vae](../../crates/image-vae/src/decoder/nhwc.rs) | NHWC FP32 implicit GEMM, optional SMMLA, fused GroupNorm work and reduced-tap upsampling. | Compare matching direct 3 × 3 kernels. The optimized Rust decoder was outside the timed region. |

## Measured wide GEMM

Effective TOPS for integers and TFLOPS for floating point. Two operations per MAC. Each cell uses the median of three warm wall times after one untimed run. 1K and 4K mean M=1024 and 4096. Unsuffixed CPU rows use K=N=3072, `_wide` uses K=4096 and N=16384, `_dit` uses K=N=4608. 4P pins to CPUs 4–7, 8c to 0–7.

| Kernel | 4P 1K | 8c 1K | 4P 4K | 8c 4K |
|---|---:|---:|---:|---:|
| q4k | 1.041 | 1.343 | 0.968 | 1.078 |
| q6k | 1.037 | 1.292 | 0.964 | 1.249 |
| q80 | 1.043 | 1.320 | 0.972 | 1.268 |
| smmla | 1.516 | 1.915 | 1.354 | 1.875 |
| bfmmla | 0.201 | 0.254 | 0.201 | 0.255 |
| i8g | 1.291 | 1.629 | 1.367 | 1.819 |
| sdot | 1.257 | 1.560 | 1.321 | 1.611 |
| fp16 | 0.333 | 0.501 | 0.359 | 0.526 |
| fp32 | 0.328 | 0.379 | 0.325 | 0.379 |
| q4k_wide | 1.043 | 1.294 | 0.875 | 1.217 |
| q6k_wide | 0.975 | 1.198 | 0.873 | 1.163 |
| q80_wide | 0.864 | 1.271 | 0.903 | 1.221 |
| smmla_wide | 1.245 | 1.947 | 1.378 | 1.817 |
| bfmmla_wide | 0.201 | 0.264 | 0.198 | 0.260 |
| q4k_dit | 1.045 | 1.338 | 1.045 | 1.338 |
| q6k_dit | 1.021 | 1.322 | 0.867 | 1.181 |
| q80_dit | 1.045 | 1.366 | 0.874 | 1.089 |
| smmla_dit | 1.485 | 1.968 | 1.262 | 1.767 |
| bfmmla_dit | 0.180 | 0.251 | 0.195 | 0.259 |
| i8g_dit | 1.398 | 2.018 | 1.340 | 1.968 |
| sdot_dit | 1.279 | 1.616 | 1.213 | 1.588 |

`i8g` and `sdot` use existing integer-only 8 × 8 and 4 × 4 kernels plus tile writeback. The new [assembly](../../tools/lab/dit46/tile.S) keeps 16 accumulators and eight input vectors live, then unzips row fragments into strided stores. SMMLA consumes eight K elements per step, BFMMLA four. FP16 uses `oxe_dot_f16_tile`, FP32 uses `i8g_fattn_qk_f32` for eight rows. The ggml runs use fixed 0x30 packed weights and real activation quantizers. All operands are reused. Timing excludes quantization, packing and Rust scheduling. Raw INT8 omits scale application, block corrections and conversion to floating point.

For M=4096 and K=N=3072 the raw INT8 operation count is 77.31 billion. Reading both packed matrices once and writing INT32 once costs 72,351,744 bytes, about 1069 operations per byte. The 1.875 TOPS run would require only 1.75 GB/s at that ideal reuse. Real panel reloads cost more. This compulsory-traffic estimate leaves actual DRAM bandwidth and the bottleneck of each operation open.

### Vulkan GEMM

The device reported Apple M2 G14G B0, Mesa 26.3.0-devel (git-2ca4e495d9), Borealis derived from Honeykrisp, Vulkan 1.4.363, subgroup size 32. The device string did not establish GPU core count. Each 8 × 8 workgroup covers 32 × 32 outputs using 4 × 4 register tiles. FP16 uses half storage **and accumulation**. FP32 uses float throughout. The two `dit` rows use K=N=4608, the others 3072. Units are TFLOPS.

| GPU | 1K | 4K |
|---|---:|---:|
| fp16 | 1.483 | 1.511 |
| fp32 | 0.961 | 0.954 |
| dit16 | 1.500 | 1.516 |
| dit32 | 0.921 | 0.904 |

Wall time covers submit through queue idle, including a host-read barrier on coherent memory. Recording, compilation and allocation are excluded. Descriptor ranges of 512, 128 and 512 MiB accommodate the largest convolution. A 16 GiB host cannot fit even the roughly 17.3 GB of FP16 block matrices alongside the rest of the graph. Staging or conversion costs are missing from the GPU projection.

## Measured attention, modulation and convolution

Milliseconds. Attention covers **one head** with online softmax and no full score matrix. Modulation covers 3072 channels. For convolution the two sizes instead mean **512² and 1024²**, NHWC, 128 input and output channels, stride one, zero padding, FP32, one layer. CPU `conv` uses an OpenMP loop with vectorized output channels. `conv_asm` instead holds four pixels by sixteen channels in registers, reuses each weight vector across four FMLAs, and handles horizontal padding in a four-pixel scratch patch. Both compare with the same Vulkan shader.

| Operation | 8c 1K | GPU 1K | 8c 4K | GPU 4K |
|---|---:|---:|---:|---:|
| flash | 1.709 | 1.991 | 25.576 | 25.085 |
| flash256 | 2.930 | 3.462 | 44.857 | 51.506 |
| attn | 29.888 | 31.856 | 369.484 | 357.886 |
| ada | 0.573 | 0.584 | 2.228 | 1.774 |
| norm | 0.596 | 0.732 | 2.753 | 2.388 |
| qkrope | 0.623 | 0.888 | 2.717 | 2.979 |
| rope3 | 0.624 | 0.868 | 2.650 | 3.028 |
| conv | 582.766 | 89.727 | 2576.280 | 358.351 |
| conv_asm | 189.914 | 89.727 | 781.170 | 358.351 |

- `flash` and `flash256` use D=128 and 256. CPU prescales and packs Q/K/V before timing, then processes eight queries in 128-key chunks. GPU distributes a query over 32 lanes, reduces QK across the subgroup and updates maximum, denominator and PV every eight keys. D=256 uses two vec4 slices per lane.
- `attn` shows the initial D=128 alternatives. CPU handles a query per loop iteration. Each GPU invocation holds a full query and output and updates online softmax per key.
- `ada` combines RMSNorm, scale, shift and gate. `norm` covers one Q or K tensor, 24 heads of 128. `qkrope` and `rope3` fuse that norm with precomputed two- or three-axis rotations, synthetic 64-column coordinates and a constant third coordinate. These cost proxies differ from the model's learned scales, residual gates and MRoPE sections. The CSV reports logical GB/s for these four rows, counting one FP32 read and write per element. This excludes coefficients and extra reads.

At 4K, `ada` delivered 45.2 logical GB/s on CPU and 56.7 on GPU. These small passes and the 4096-token attention cost illustrate why wide dense GEMM alone cannot predict the step time. Short runs are noisy, especially M=128, where CPU Q4_K ranged from 0.536 to 1.051 TOPS. The CPU and GPU comparisons used separate runs, with no power or clock lock.

## Seconds per image, modeled

| Side and path | Encode | Linear | Attention | Mod + QK | VAE | Total |
|---|---:|---:|---:|---:|---:|---:|
| 512 Q4_K | 3.0 | 179.0 | 27.2 | 2.4 | 6.2 | 217.8 |
| 512 ASM | 3.0 | 121.7 | 27.2 | 2.4 | 6.2 | 160.5 |
| 512 Borealis | 3.0 | 159.6 | 32.2 | 2.8 | 3.0 | 200.6 |
| 512 Hybrid | 3.0 | 121.7 | 27.2 | 2.4 | 3.0 | 157.3 |
| 512 Hybrid i8g | 3.0 | 118.7 | 27.2 | 2.4 | 3.0 | 154.3 |
| 512 X high | 0.4 | 43.8 | 51.7 | 2.8 | 0.6 | 99.2 |
| 512 X low | 0.4 | 43.8 | 272.7 | 2.8 | 1.4 | 321.0 |
| 1024 Q4_K | 3.0 | 656.4 | 350.3 | 9.0 | 26.5 | 1045.2 |
| 1024 ASM | 3.0 | 497.1 | 350.3 | 9.0 | 26.5 | 885.9 |
| 1024 Borealis | 3.0 | 579.4 | 402.3 | 8.3 | 13.1 | 1006.0 |
| 1024 Hybrid | 3.0 | 497.1 | 350.3 | 9.0 | 13.1 | 872.5 |
| 1024 Hybrid i8g | 3.0 | 446.3 | 350.3 | 9.0 | 13.1 | 821.7 |
| 1024 X high | 0.4 | 160.4 | 694.5 | 8.3 | 4.7 | 868.3 |
| 1024 X low | 0.4 | 160.4 | 3666.1 | 8.3 | 16.8 | 3852.0 |

The [upstream block](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/modeling_ideogram4_6.py) uses width 4608, 18 heads of 256 and gated intermediate width 12288. The [pipeline](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/pipeline_ideogram4_6.py) uses 8× compression and 2 × 2 patches. The [calculator](../../tools/lab/dit46/project.py) assumes 12 CFG-free passes, 34 layers each, batch one and no reference image.

- Text-only Qwen3-VL-8B encode costs approximately 2 × 8 billion × 128 operations once. All M2 rows use CPU Q4_K at M=128. For side S, L=(S/16)²+128 includes text in the unified sequence.
- Linear work is 408 × 2L × (4 × 4608² + 3 × 4608 × 12288). Attention is 408 × 4L² × 4608. Apply the corresponding 1K or 4K 4608-square rate and D=256 attention rate. Scale four modulation passes and two Q/K passes by element count. A square rate ignores rectangular projection efficiency.
- The [FLUX.2 decoder](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/autoencoder.py) estimate counts convolutions through 512, 512, 256 and 128 channels, including upsampling, shortcuts and projections. Apply the final-stage convolution rate throughout. Add a D=512 attention head at (S/8)² positions using the D=256 rate. Extrapolation to 16384 positions is especially uncertain.
- Q4_K uses CPU quantized prefill and ASM uses raw CPU INT8. Both use the tiled floating CPU attention and CPU assembly decoder proxies. Borealis uses GPU FP16 dense and GPU FP32 attention, modulation and decoder. Hybrid keeps the transformer on CPU and moves only the VAE to the GPU. Hybrid i8g uses the existing raw integer tile instead of the new assembly. All raw INT8 scenarios omit scaling and conversion. No image fidelity claim follows.
- X high and X low are Snapdragon X Elite sensitivity cases. Both assume 50% of the [10.9477 TFLOPS Hexagon v73 FP16 tile](MAGIC1-LIVE-RUST-HEXAGON-HMX-JIT.md) for encode, dense and convolution. The advertised 45 TOPS INT8 ceiling does not measure sustained W8A8. For attention, try the [Adreno X1-85 FP16 register loop and four-token GEMM](../../tools/gpu-micro/results-20261110.txt) at 96.6 and 18.3 GMAC/s, doubled to GFLOPS. Neither measured attention. Use M2 GPU modulation time as a placeholder. These are scenarios with no guaranteed bounds. The [0.566 TOPS Adreno quantized result](X-ELITE-ASYNC-ADRENO-PREFILL.md) uses different arithmetic.
- Kernel times are added serially. Exclusions include model loading, packing, precision conversion, weight traffic beyond hot tests, CPU/GPU handoff, conditioning projections, nonlinearities, decoder normalization, scheduler, image encoding and sustained thermal effects.

## Reproduction and checks

From the repository root on Linux M2 with GCC, OpenMP, Cargo, Vulkan headers and loader, and glslc. The runner uses temporary build directories, assumes one hardware Vulkan device with 32-lane arithmetic subgroups and checks available memory. For separate headers set `CPLUS_INCLUDE_PATH` to their include directory.

```sh
tools/lab/dit46/run.sh > timings.csv
python3 tools/lab/dit46/project.py < timings.csv
```

[Raw timings](IDEOGRAM-46-ARM64-VULKAN-PROTOTYPE.csv) include all three samples. The fixed-shape harness compares every square raw INT8 output against both existing integer kernels at M=1024 and 4096, K=N=3072 and 4608. It checks 16 scalar outputs per new assembly case (integer exact, BF16 relative tolerance 0.001). Existing quantized prefill gets a finite nonzero smoke check. Floating CPU GEMM uses constant inputs with a known last output. Vulkan and CPU auxiliary operations check nine scalar outputs per case including boundaries at absolute error below 0.0001. The half reference rounds every accumulation to half. These checks do not establish strict model equivalence.
