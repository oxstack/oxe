# Apple Silicon lab · ARM64 panels and fused Vulkan matmul

14 December 2026 · Apple M2 (4P+4E, 16 GiB unified RAM, Linux aarch64, Mesa Borealis Vulkan 1.4) · [oxe base 56f857d](https://github.com/oxstack/oxe/tree/56f857dbbe15efbe6ef65bf9d8d21f3bb55513cf) · [reproduction files](../../tools/lab/apple_mlx/)

Keep strict inference unchanged. The strongest lead for image generation is resident tiled matmul. For text, attention has a measurable speed advantage and a reproducible numerical discrepancy. These are lab measurements with synthetic weights except for the explicitly marked model runs. No Qwen4 or Ideogram checkpoint was available.

## What Linux reports

| Probe | Result |
|---|---|
| Kernel | 7.3.0-11-1-ARCH, 16,384-byte pages |
| CPUs 0–3 / 4–7 | Blizzard / Avalanche, capacities 522 / 1024, MIDR 0x611f0320 / 0x611f0330 |
| CPU 7 sysfs | 128 KiB L1D, 192 KiB L1I, 16 MiB L2 shared by 4–7. No coherency_line_size file |
| CTR_EL0 | 0x9444c004, DminLine = 4 × 2⁴ = 64 bytes |
| AT_HWCAP / AT_HWCAP2 / AT_HWCAP3 | 0xffb3ffff / 0xa6181 / 0xf000000000000000 |

All eight CPUs advertised the same features in /proc/cpuinfo.

```text
fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 asimddp sha512 asimdfhm dit uscat ilrcpc flagm ssbs sb paca pacg dcpodp flagm2 frint i8mm bf16 bti ecv apple_amx apple_prsv apple_afp apple_apflg
```

This includes scalar/vector half, FHM, dot product, I8MM and BF16. No SVE or SME flag. **This kernel exposes AMX as an experimental feature.** The running kernel's build header at `arch/arm64/include/uapi/asm/hwcap.h` defines Aurora experimental Apple bits 60–63 of AT_HWCAP3 as AMX, PRSV, AFP and APFLG. The installed generic /usr/include/asm/hwcap.h lacks those definitions. This observation establishes advertisement only. No AMX opcode, private interface, register write or privilege change was used.

For [Linux ISA dispatch](https://docs.kernel.org/arch/arm64/elf_hwcaps.html), check all required HWCAP bits first. At pool creation read the pinned CPUs' sysfs MIDRs, masking implementer [31:24] and part [15:4]. Specialize only a homogeneous measured set (Apple 0x61, part 0x033 here), then select by format, K, N and lane count. Keep existing Oryon choices independent. Use the portable supported path for unknown features and mixed pools. Read [userspace CPU registers](https://docs.kernel.org/arch/arm64/cpu-feature-registers.html) only when supported. Treat DminLine as a minimum. Use sysconf for page size and preserve the existing 128-byte Padded alignment in crates/sched.

## Kernel results

### Four performance cores

Two consecutive passes below. Each cell is the median of seven timed calls with rotating order. Each call uses four pinned threads, K=2048, 2048 output rows per panel batch per thread, deterministic packed inputs and 16 KiB aligned allocations. Decode streams four batches per thread (32,768 rows total). Wide M uses one (8192 rows total). GB/s = logical packed weight bytes / wall time / 10⁹. Gop/s = 2MNK / wall time / 10⁹. These are effective rates, with cache reuse possible. No hardware counter measures physical DRAM traffic or instruction pipe utilization here.

VL calls the current oxe_vl_gemv, in groups of eight for M=128. W14 uses the Wave 14 trial/verify leaves, including the trial Q8_0 decode path. W12 uses temporal loads with selected hints. W13 uses the four-row LDNP variant. W14 doesn't have a blanket 64-byte PRFM loop. The LDP columns replace Wave 14 LDNP and either omit hints or issue PLDL1STRM one record ahead at the specified spacing. Q4_K and Q6_K retain independent unrolled SDOT chains. Q8_0 LDP128 decode splits two integer accumulators into four, merging before float conversion. Paired Q8_0 wide uses SMMLA. The wide trial walks output panels outside M. This compares ways to compose a wide GEMM from packed leaves, separate from the full server prefill path.

| Format, M, unit | Pass | VL | W14 | LDP | LDP64 | LDP128 | W12 | W13 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K, M1, GB/s | 1 | 65.257 | 66.371 | 55.020 | 56.968 | 53.984 | 52.928 | 62.061 |
| Q6_K, M1, GB/s | 1 | 48.935 | 48.746 | 48.346 | 54.487 | 49.324 | 48.488 | 49.084 |
| Q8_0, M1, GB/s | 1 | 52.819 | 50.730 | 47.477 | 47.436 | 47.074 | — | — |
| Q4_K, M128, Gop/s | 1 | 833.855 | 454.343 | 453.945 | 440.221 | 449.611 | — | — |
| Q6_K, M128, Gop/s | 1 | 824.735 | 311.417 | 311.106 | 300.109 | 307.700 | — | — |
| Q8_0, M128, Gop/s | 1 | 894.190 | 603.438 | 548.422 | 514.850 | 526.030 | — | — |
| Q4_K, M1, GB/s | 2 | 65.640 | 67.004 | 55.814 | 57.387 | 54.347 | 53.882 | 63.336 |
| Q6_K, M1, GB/s | 2 | 49.424 | 49.090 | 48.522 | 55.133 | 49.552 | 48.827 | 49.389 |
| Q8_0, M1, GB/s | 2 | 52.564 | 51.016 | 47.904 | 47.480 | 47.250 | — | — |
| Q4_K, M128, Gop/s | 2 | 833.383 | 454.528 | 453.797 | 439.831 | 449.652 | — | — |
| Q6_K, M128, Gop/s | 2 | 833.283 | 311.511 | 311.679 | 300.164 | 307.806 | — | — |
| Q8_0, M128, Gop/s | 2 | 1009.210 | 669.882 | 668.634 | 638.855 | 647.935 | — | — |

Every timed result matched the VL oracle byte-for-byte, including all 1,048,576 output floats per wide case. This establishes 0 ULP on the tested inputs. Q6_K LDP64 achieved +11.3% and +11.6% versus VL. Q4_K and Q8_0 lost throughput with the same change. Keep the multi-lane VL path. Next test Q6_K alone across shapes and larger streams before dispatch. In an earlier 131,072-row sweep Q6_K VL/LDP64 reached only 44.970/45.679 GB/s, so the benefit depends on working set.

Two writers on CPUs 4 and 5 each issued one million relaxed atomic increments. Median times for 64/128/256-byte spacing were 2.1057/2.0930/2.1113 ms and 2.1043/2.0821/2.0721 ms. No meaningful penalty at 64 bytes in this test. It cannot determine the physical coherence granule.

### Borealis

vulkaninfo reported Apple M2 G14G B0, Vulkan 1.4.363, Mesa 26.3.0-devel 2ca4e495d9, Borealis derived from Honeykrisp. One graphics/compute/transfer/sparse queue, 32 KiB shared memory, fixed subgroup 32 with arithmetic, shaderFloat16, shaderInt8, 8/16-bit storage buffers and VK_KHR_cooperative_matrix rev 2. The property query confirmed subgroup 8×8×8 FP16 inputs and FP32 result/accumulator.

The vector shader assigns one subgroup per output, K=2048 and N=32768. Packed Q4_K consumes both nibble planes from one word. The matrix shader uses 128 threads, a 64×64 output tile, K steps of 32, 8 KiB shared staging and 8×8 cooperative operations. K=4608, N=1024 represents a column slice at Ideogram width. Both paths unpack weights in the shader, round to FP16 and accumulate in FP32. No full dequantized matrix is materialized.

| Format | M | Pass 1 ms | Pass 1 rate | Pass 2 ms | Pass 2 rate | Unit |
|---|---:|---:|---:|---:|---:|---|
| Q4_K | 1 | 1.358632 | 27.7844 | 1.121756 | 33.6515 | GB/s |
| Q4_K | 1024 | 6.943701 | 1.3917 | 6.946243 | 1.3912 | TFLOP/s |
| Q4_K | 2048 | 13.372859 | 1.4453 | 13.298483 | 1.4534 | TFLOP/s |
| Q4_K | 4096 | 26.168089 | 1.4772 | 26.191130 | 1.4759 | TFLOP/s |
| Q8_0 | 1 | 1.548008 | 46.0612 | 1.584716 | 44.9943 | GB/s |
| Q8_0 | 1024 | 6.973910 | 1.3857 | 6.949743 | 1.3905 | TFLOP/s |
| Q8_0 | 2048 | 13.330608 | 1.4498 | 13.086941 | 1.4768 | TFLOP/s |
| Q8_0 | 4096 | 25.630919 | 1.5081 | 25.967170 | 1.4886 | TFLOP/s |
| Q4_K packed | 1 | 1.296465 | 29.1167 | 1.004755 | 37.5701 | GB/s |

Three warmups then nine submissions per cell. Median host time covers submit through queue idle with coherent resident buffers, excluding compilation, allocation, initialization and CPU checks. Rates use packed bytes for M=1 and 2MNK operations otherwise. CPU and GPU decode have equal shapes and logical byte counts, different activation arithmetic and layouts. Neither GPU format consistently beat 4P here. The packed Q4_K result varied substantially. No full-model GPU decode gain follows from these rates. Nanbeige's main Q6_K format would also need its own shader.

All vector outputs and 4096 distributed matrix outputs per shape matched a scalar reference bitwise. All outputs were finite. Fixed power-of-two factors, randomized payload and bounded dyadic activations isolate indexing and dequantization. The GPU reference is independent of the CPU VL oracle. Real model scales, reduction orders and CPU activation quantization still need differential tests before any lossless claim.

### Model runs on this checkout

Fresh plain servers, default CPU placement, greedy /completion, 4096 context and ubatch, no draft, four-token warmup. For the Wave 14 test, Vulkan was disabled. Two short prompts (7 and 8 tokens) generated 48 tokens apiece in each process. The stock/trial/trial/stock order reduces order bias.

| Nanbeige Q6_K | Prompt A tok/s | Prompt B tok/s |
|---|---:|---:|
| Stock 1 | 7.7247 | 7.7306 |
| LDP128 1 | 7.7243 | 7.7252 |
| LDP128 2 | 7.7306 | 7.6743 |
| Stock 2 | 7.6788 | 7.7302 |

All token IDs matched across builds. Arithmetic mean 7.7161 → 7.7136 tok/s (−0.032%). This only measures the effect of replacing dispatched Wave 14 leaves. No per-leaf hit counts were collected.

A second series changed only the Wave 14 Q6_K leaf to LDP64. In the same order, the two prompt rates per server in tok/s were 7.6812/7.7287, 7.7315/7.7271, 7.7316/7.7332 and 7.7281/7.7362. Stock averaged 7.7185 and trial 7.7309 (+0.16%). All generated IDs matched. The 2048 × 2048 panel gain did not carry through at that magnitude. The dispatch predicate covers only selected shapes. In particular, the 10752-wide FFN down projection falls outside it. Profile shape coverage before a wider rollout.

For attention, each stock server summarized the same 7200-character Rust slice with a cold prompt and 32 output tokens. These are single runs with OXE_VK_ATTN=0 and on. The figures measure the server modes, without per-dispatch tracing.

| Model | Input | CPU PP tok/s | Vulkan PP tok/s | Change | First differing ID |
|---|---:|---:|---:|---:|---|
| Nanbeige Q6_K | 2366 | 50.091 | 55.514 | +10.83% | All 32 matched |
| MiniCPM5 Q4_K_M | 2105 | 131.589 | 151.527 | +15.15% | Token 3 |

MiniCPM5 process VmHWM was 10,348,992 KiB on CPU and 10,539,808 KiB with Vulkan. Both reported VmSwap 0 KiB. Process counters may omit device allocations. SHA-256 of compact JSON token arrays follows.

| Engine mode | Digest |
|---|---|
| Nanbeige both | `d2c4c66bdff4e7e775649becb2631fd08b2da7386cdc00537827d3dc58b6d1ce` |
| MiniCPM5 CPU | `8a76dae0ec6d7503c628ff7726c8c81a0b09dd54a580ed3af377e7b72bf898ea` |
| MiniCPM5 Vulkan | `0a5d9fbf0d46ec2fa1b86e274cc7c88c7b6eeedad28c8a608684a6b98455ded0` |

This raw completion differs from the prior [chat showcase](APPLE-M2-OXE-VS-LLAMACPP.md), which recorded greedy divergence on both models. Matching one prompt cannot establish exactness.

## Attention and the strict contract

The existing F16 label describes KV storage. Disassembling the three embedded GQA8/6/16 F16 modules shows FP32 result types for the floating adds, multiplications, extended math and divisions, including vector forms. GQA8 uses FP32 dot products. GQA6 uses FP32 FMA. A Float16 capability alone does not identify the accumulator. The requested FP32 accumulation experiment therefore uses those existing pipelines.

| Live fixture | CPU comparison | Unequal FP32 bit patterns | Max absolute vs CPU | Max absolute vs FP64 |
|---|---|---:|---:|---:|
| MiniCPM5-style GQA8, 1024 × 37 | pfg_kq_f32 | 75,763 / 75,776 | 1.094e-4 | 4.647e-6 |
| Nanbeige GQA6, 48 query heads | pfg_kq_f32 | 227,283 / 227,328 | 1.673e-4 | 5.331e-6 |

All nine live tolerance tests passed. On the separate 5600 × 1024 MiniCPM5-style fixture, the harness reported 116.22 ms for eight CPU threads, Vulkan F16 63.62 ms including transfers (62.22 ms GPU only), Vulkan Q8 131.13 ms including transfers. **1.83×** for F16 on that fixture fails the bitwise gate.

There is a concrete discrepancy even with FP32 dot products. [CPU PFG](../../crates/kernels-sys/csrc/oxe_pfg.cpp) computes exponential weights with ggml_v_expf, narrows them to half and widens those rounded values for the denominator. Its kq_f32 switch selects FP32 QK and PV kernels, while the half probability buffer remains. GPU tile boundaries, reduction order, exponential implementation and intermediate rounding all need comparison. First capture one row after QK, max, exp, half conversion, denominator and PV. Match chunk boundaries and CPU rounding before optimizing. Preserve the CPU output as the strict oracle even if GPU is closer to FP64.

## Why the earlier 4K summary regressed

Reanalysis of [the archived raw requests](APPLE-M2-OXE-VS-LLAMACPP.json), build 6fa9eb5, MiniCPM5 Q4_K_M, four performance cores, plain vs DSpark plus WorkspaceSam. These are historical server measurements.

| Cold input | Output | Proposed | Accepted | Rejected | Plain decode ms | Strict decode ms |
|---|---:|---:|---:|---:|---:|---:|
| 2,129 | 64 | 59 | 33 | 26 | 3058.45 | 2973.60 |
| 4,061 | 64 | 95 | 33 | 62 | 2957.99 | 3832.05 |

Both summaries saved the same number of output positions through acceptance. At 4K, 34.7% of proposals survived versus 55.9% at 2K. The extra 36 proposals yielded zero additional accepted tokens. Plain improved slightly while strict cost an extra 874.06 ms versus plain at 4K (21.64 → 16.70 tok/s). The warm edit accepted 186/186 proposals for 192 outputs. Acceptance per proposed token explains why using 33/64 alone obscures the cost. Longer KV reads and wider MoE verification are plausible contributors. The logs combine draft sources and lack phase timings, so they cannot isolate DSpark's share.

Instrument draft, target verification, rollback and accepted tokens per round by proposer. Compare plain, SAM alone, DSpark alone and combined at identical histories and several draft depths. Shorten or skip future speculation if observed total time per committed token exceeds matched plain cost. Never change target acceptance, sampling correction, strict prefill or KV isolation.

## What to transfer from MLX

* [MLX Metal quantization](https://github.com/ml-explore/mlx/blob/30cf178bb981dfe50d6a24ac9def412f16c1bce2/mlx/backend/metal/kernels/quantized.h) distinguishes vector, tiled matrix and split-K paths. Its fast vector loop shares activation work across output rows. Try that next for low-M decode. Keep GGUF arithmetic explicit. Q4_0 has a signed half scale and centered nibbles per 32. Q4_K has eight groups of 32 with packed 6-bit scales/minima and two superblock factors per 256. Generic affine group-32 storage cannot simply reinterpret either format. Avoid a second resident weight copy.
* [mlx-lm Qwen4 experimental layers](https://github.com/ml-explore/mlx-lm/blob/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/models/qwen4_exp/layers.py) use fast RMSNorm and a combined QKV projection in the convolution branch. [Compiled SwiGLU](https://github.com/ml-explore/mlx-lm/blob/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/layers/common.py) combines SiLU and multiply. For oxe, measure reusing a normalized, once-quantized activation across projections and writing SwiGLU directly into the down-projection packer. Preserve existing rounding points. A single fused RMSNorm+QKV kernel is a proposed experiment.
* [MLX split attention](https://github.com/ml-explore/mlx/blob/30cf178bb981dfe50d6a24ac9def412f16c1bce2/mlx/backend/metal/kernels/sdpa_vector.h) merges partial results with exponential rescaling. [mlx-lm](https://github.com/ml-explore/mlx-lm/blob/ba37bdb78c9990b248a22a3b9994eb30722ace08/mlx_lm/layers/attention.py) has separate quantized-cache and fast attention paths. oxe already has split-KV verify shaders. Sweep split count for long KV and small query batches with bounded partial storage. Include the merge and queue waits, and test exactness after each split.
* [mflux Flux3 attention](https://github.com/filipstrand/mflux/blob/6fd387f1b8a847936aabcad472698ebef708797f/src/mflux/models/flux3/model/flux3_transformer/flux3_attention.py) delegates attention to fast SDPA. For [Ideogram](IDEOGRAM-46-OXE-ARCHITECTURE.md), start with resident projection tiles and reusable activation buffers, then add noncausal attention and measure whole denoising steps with image-error checks. Budget all weights, scratch, KV and desktop headroom before dispatch. Neither unified memory nor the Vulkan heap guarantees a free second model copy.

## Reproduce

From a clean checkout of this lab commit with the v0.5.18 tag, GCC/G++ with OpenMP, Rust/Cargo, Python 3, Vulkan headers/loader/tools, glslc and SPIR-V Tools. Use a disk-backed target directory. The lab expects one M2 GPU on queue family zero, CPUs 4–7 available and a free loopback port 18529. Run sequentially with other inference jobs stopped. The model runs use the standard repack cache and require substantial RAM and disk headroom.

```bash
lab=tools/lab/apple_mlx
"$lab/probe.sh"
"$lab/build.sh"
for pass in 1 2; do
    "$lab/cpu.sh"
    "$lab/gpu.sh"
done
python3 "$lab/model.py"
python3 "$lab/model.py" --mini
"$lab/build.sh" q6-64
python3 "$lab/model.py" --decode-only
```

The build script instruments a temporary archive for test-only mismatch counters and replaces its Wave 14 assembly. The release server comparison uses the same dispatch predicates and changes only those Wave 14 leaves. The extra Q8_0 decode trial is compiled only in the standalone harness. The server uses the original Q8_0 single-lane implementation. The model script expects Nanbeige Q6_K and MiniCPM5 Q4_K_M in model-specific directories under ~/Data/models. No model download is performed.
