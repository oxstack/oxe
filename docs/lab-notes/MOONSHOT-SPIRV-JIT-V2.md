# Direct SPIR-V 1.6 JIT v2 on Apple M2

14 December 2026 · [aligned implementation](https://github.com/oxstack/oxe/commit/9b8d638038d9c7b464675b977bb2c16686943add) · [packed variant and final draft loop](https://github.com/oxstack/oxe/commit/65d4fc1b51a6f56648ebbc900743ebd8166f1c8a) · [v1 baseline](MOONSHOT-SPIRV-JIT-FULL-GPU.md) · Linux aarch64, Apple M2 (4P + 4E, 16 GiB unified RAM), G14G B0, Mesa Borealis, Vulkan 1.4.363, Rust 1.100.1.

**Keep automatic placement on CPU.** The isolated GPU target surpassed CPU decode and substantially improved prefill. It missed the llama.cpp decode rate and disagreed with two CPU winners in 65 same-history comparisons. The benchmark never feeds its approximate KV or draft decisions to a strict engine, sampler, prefix store or server.

## Nanbeige4.3-3B-Q6_K

Live reruns on the same machine. Rates are tokens/s. PP measures the entire prompt from empty KV. For oxe, TG64 follows PP64. The llama.cpp controls use llama-bench's separate PP and TG workloads. These generators and histories differ.

| Path | PP64 | PP512 | TG64 |
|---|---:|---:|---:|
| oxe CPU, four P cores | 74.46 | 58.28 | 7.53 |
| oxe direct JIT v1, 1e2b936 | 43.11 | 40.81 | 7.10 |
| oxe direct JIT v2, aligned | 101.10 | 93.97 | 7.91 |
| oxe direct JIT v2, packed | 94.12 | 87.80 | 9.40 |
| llama.cpp Vulkan, 99 layers requested | 80.47 ± 0.02 | 90.94 ± 0.00 | 9.67 ± 0.00 |

These are individual oxe observations and two-repetition llama-bench means with its reported deviations. The v1 PP512 rerun also had development activity on the machine. Its earlier recorded rate was 41.55. No local build ran during the v2 throughput measurements. The CPU row comes from the aligned run. Paired CPU rates for the packed run were 74.67 PP64, 61.24 PP512 and 7.53 TG64. No speedup is claimed for production requests.

The aligned variant led PP512, 3.03 tok/s above the llama.cpp control. The packed variant led oxe decode, 0.27 tok/s below llama.cpp. Each row uses the same representation for both phases.

The aligned representation reads a logical 6,866,190,336 matrix bytes per generated token, including both loops and the output head. That gives **54.33 GB/s** at 7.9134 tok/s. Using the original 5,809,741,824 GGUF bytes gives 45.97 GB/s. Neither figure measures physical DRAM traffic. The target allocated 4,494,538,752 logical Vulkan buffer bytes and emitted 27 modules through PP64 and TG64. Each forward used one submission, including the eight scratch chunks of PP512.

The `packed` variant reduces each Q6_K block from 256 to 212 bytes, using three adjacent u32 words per 16 weights. The three pairs of spare high bits carry the last six-bit code. Each block retains the 18 original scale bytes and adds two padding bytes. This saves 505,257,984 allocated bytes, for 3,989,280,768 total. The two-loop model reads a logical 5,855,674,368 matrix bytes per token, or 55.06 GB/s at 9.4025 tok/s. No duplicate aligned copy stays resident.

### GPU timestamps

One additional PP64 and its first decode token, before the uninstrumented warmup and timing. The profiling command resets a timestamp query pool, writes a top-of-pipe timestamp, then writes a bottom-of-pipe timestamp after each dispatch. Adjacent deltas include intervening barriers. Each pair of columns is a separate run. The table groups those deltas across 44 logical layers and uses the queue's valid-bit mask and device timestamp period (1 ns here). Readback follows the fence. Timestamps perturb scheduling, so the totals need not match wall time.

| Dispatch group | Aligned PP64 ms | Aligned TG1 ms | Packed PP64 ms | Packed TG1 ms |
|---|---:|---:|---:|---:|
| Embedding | 0.000 | 0.000 | 0.000 | 0.000 |
| RMSNorm and residuals | 8.379 | 5.609 | 8.448 | 5.487 |
| Q, K, V projections | 132.294 | 24.632 | 137.898 | 22.853 |
| RoPE and KV append | 3.921 | 1.700 | 3.899 | 1.584 |
| Causal attention | 10.452 | 2.173 | 10.415 | 2.241 |
| Attention output | 97.824 | 15.336 | 100.005 | 12.928 |
| Gate, up and SwiGLU | 243.871 | 52.120 | 268.440 | 41.686 |
| Down | 161.645 | 27.575 | 166.511 | 23.360 |
| Vocabulary head | 9.027 | 9.000 | 8.991 | 8.957 |
| Total | 667.413 | 138.145 | 704.607 | 119.095 |

Embedding returned identical timestamps. Its duration is unresolved. Gate/up and down together used 79.70 ms in the aligned decode and 65.05 ms in the packed decode. V1 already fused gate/up with SwiGLU and tiled up to 16 prompt rows per lane. The new work changes how those rows share the weights.

### Kernel choices and AGX

- Rust emits the SPIR-V words directly. The Vulkan driver performs machine code generation. The JIT needs no GLSL compiler. A device probe checks the extension, compute stage, Vulkan memory model, 32-lane subgroups and a non-saturating 8×8×8 FP32 subgroup matrix shape. Unsupported devices retain the scalar prefill path.
- Each cooperative subgroup covers 16 output columns and 8, 16 or 32 token rows. Two lanes unpack each 32-value weight strip into Workgroup memory with a 36-float pitch. The shader loads row-major activations and transposed weights and accumulates FP32 fragments. Shared storage is reused for the output and fused gate epilogue. A 64-row by 8-column pilot spilled 55 values with 59 fills and 268 bytes of scratch in one shader. It was discarded.
- The aligned decode path loads aligned 128-bit strips. Four dot products reuse each lane's 16 activation values. Paired gates cover two output channels. Each lane scales the partial dot once per strip. A pilot with eight products slowed short decode to 7.24 tok/s versus 7.54 with four under build load. The Q6_K repack maps each biased code to signed six-bit two's complement and preserves the original FP16 scale bits and signed group multipliers. Q8_0 scale bits and bytes also survive unchanged.
- A 128-thread workgroup reduces RMS sums through subgroup partials. Q/K/V share the normalized input and write disjoint outputs between the norm and RoPE barriers. RMSNorm remains a separate dispatch.
- A cache-disabled PP64 + TG16 dump including both verification widths contained 49 shader reports. All 49 reported zero scratch and 0:0 spills and fills. Peak register count was 199 GPRs. The dump includes `simd_matrix_fmadd32` and four-component integer loads. The packed run had another 49 reports, peaking at 207 GPRs, also with no spills, fills or scratch. The MiniCPM5 streamed PP16 + TG2 dump had 35 reports with no scratch or spills and a peak of 167 GPRs. This observation covers those compiled variants on this driver.

## Quality and numerical experiments

For replay, the GPU starts with its own PP64 KV, then consumes each previous **CPU** winner. Every comparison includes all 166,144 logits. The maximum spans the prefill output and 64 decode steps. Cosine is the minimum per row. Independent greedy hashes cover the 65 little-endian u32 winners including the first prediction.

| Run | Max absolute logit difference | Minimum cosine | Same-history top-1 |
|---|---:|---:|---:|
| v1 | 3.5331345 | 0.987841 | 63/65 |
| v2, both layouts | 3.5333939 | 0.987839 | 63/65 |

The v2 PP512 control picked ID 825 on both paths with 0.6757803 maximum difference. On PP64 + TG64 the CPU hash was `e3257448e49c94456da1a0e471f42bb6e6a52650b5db56d7a69a8aff2f53375a`. Both GPU versions produced `e6ce6824e0a0506ad070436439cecc2be43f563d0caef0e8fe252649b8c28e1b`.

The repack unit test reconstructs every six-bit code and checks both scale fields. There is no conversion of the product of those scales to half precision. The [CPU path](../../crates/model/src/engine/kv8.rs) chooses KV8 for this model by default. Its matrix kernels also quantize activation blocks. The GPU normally uses floating-point activations and FP32 KV. Two optional diagnostics round the operands and dequantize them back to FP32 before the GPU dots. These preserve the GPU reduction order, RoPE calculation and online softmax.

| Development ablation, PP64 + TG64 | Max absolute difference | Minimum cosine | Top-1 |
|---|---:|---:|---:|
| FP32 operands | 3.533169 | 0.987841 | 63/65 |
| Q8_0 attention Q, K and V only | 3.324566 | 0.990403 | 62/65 |
| Block-rounded projection activations only | 8.843865 | 0.871341 | 60/65 |
| Both | 1.615023 | 0.997971 | 64/65 |

These four pilots used the first 32×16 cooperative tile with one-subgroup RMSNorm. After the parallel RMS reduction and signed repack, both rounding switches together yielded 1.612642 and 63/65. The combined intervention reduced the peak deviation, but the effect of either switch alone did not predict the result. The remaining divergence has not been isolated to a specific layer or operation. Neither the CPU integer accumulation order nor every rounding step is reproduced. No 0.001 tolerance or strict equivalence is claimed.

## Multi-row verification and DFlash2

From the truncated PP64 state, the GPU scored 8 CPU-trajectory inputs at 38.33 rows/s with 8/8 next-token matches, and 16 at 57.57 rows/s with 16/16 matches. Each measurement follows a warm call and reads every vocabulary row. These are the aligned results. Packed throughput was 35.26 and 55.38 rows/s respectively with the same winners. Throughput here measures scoring only.

The separate end-to-end run used the installed Nanbeige4.3-3B-Dflash2-Q4_K_M companion. Four CPU workers draft up to seven successors. The GPU verifies the anchor and proposals together. Additional passes capture post-FFN hidden states for the requested layers in the unused dense-model MoE arena. On the first mismatch the GPU winner becomes the new anchor. Only committed features enter draft KV and the GPU truncates the rejected suffix. The timed loop includes drafting, verification, logit readback, greedy selection and feature injection after prompt setup.

The initial loop reached 8.63 generated tokens/s over 64 steps in 30 batches with 34 of 189 proposals accepted. The final loop updates the hot vocabulary from the prompt and generated tokens. It verifies the full eight rows even near the output limit, discarding unused rows and counting only committed tokens. Three TG64 trials reached **9.66 generated tokens/s on average** (9.67, 9.62, 9.70). Each took 29 batches with 35 of 203 proposals accepted. The spread overlaps the llama-bench figure on a different history. All three output hashes matched the standalone GPU on this workload. The companion uses an eight-position block. The 16-row measurement above exercises the target separately. This experiment makes no claim about sampled decoding or arbitrary histories.

## MiniCPM5-15B-A2.5B-Q4_K_M

The file is 8.49 GiB. The full graph requires 9,193,884,544 bytes (9.19 GB or 8.56 GiB) before alignment. Borealis offers 8,201,961,472 bytes (8.20 GB or 7.64 GiB). With `stream`, the first 22 layers stay resident. The final six layers retain their attention, router and shared expert weights and share three buffers for routed gate, up and down projections. After each of those routers completes, the host reads the 16 selected IDs per row, checks them and copies only the union of selected experts from the mapped file to their original slots. Each projection reserves the largest byte length across the six layers since the down projections mix Q4_K and Q6_K. No three-bit conversion occurs.

This uses 7,605,291,904 logical Vulkan buffer bytes (7.08 GiB). The 7.5 GiB device budget also charges allocation alignment. Process memory can be higher because the file mapping, driver and host allocations are separate. The price is six extra submissions and waits per scratch batch. PP64 plus TG64 counted 469 submissions including the two warm calls. PP512 uses 49 per prompt.

| Path | PP64 | PP512 | TG64 |
|---|---:|---:|---:|
| oxe CPU, one warm step for TG | 15.12 | 128.93 | 5.76 |
| oxe CPU, full warmup | 136.99 | — | 26.52 |
| v1 compact, historical lossy control | 9.89 | 9.88 | 5.64 |
| v2 streamed original weights | 10.01 | 10.28 | 4.85 |
| llama.cpp Vulkan, 16 layers | 37.22 ± 6.42 | 123.59 ± 42.97 | 15.41 ± 6.82 |

The v1 row is from the [original experiment](MOONSHOT-SPIRV-JIT-FULL-GPU.md). The paired CPU control and full warmup produced the same 65-ID hash. The full warmup faults in the CPU mapping and runs all greedy steps before reset. The controls demonstrate sensitivity to warmup and residency.

Original weight bits do not guarantee matching logits. The streamed target matched 62/65 CPU winners with maximum absolute error 3.7926722 and minimum cosine 0.941229. Verify8 scored 8.93 rows/s at 7/8 agreement. Verify16 scored 9.20 rows/s at 14/16. On PP512 it selected ID 112 against CPU ID 242 with maximum absolute difference 0.757061. The streamed run solves the device allocation problem and remains slower than the warmed CPU.

## Reproduction

Use the [GGUF identities](APPLE-M2-OXE-VS-LLAMACPP.json) for Nanbeige4.3-3B-Q6_K and MiniCPM5-15B-A2.5B-Q4_K_M. Set `DRAFT` to Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf. Keep all files on disk. The synthetic prompts are consecutive IDs starting at 1024. There is no prefix cache or tokenization. Each process warms a prompt and, for decode, one token, then resets logical KV. The CPU control releases its model before the GPU opens. Timers exclude model load and repack. GPU timing includes recording, submission, wait, logits readback and decode argmax. The DFlash2 loop is timed separately, immediately after prompt feature injection. Run the controls sequentially.

```sh
cargo build --locked --release -p model --features resident --example resident
bench=target/release/examples/resident
scope() {
    systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity "$@"
}
scope "$bench" "$NANBEIGE" 64 64 profile
scope "$bench" "$NANBEIGE" 512 0
scope "$bench" "$NANBEIGE" 64 64 packed profile
scope "$bench" "$NANBEIGE" 512 0 packed
scope "$bench" "$NANBEIGE" 64 64 q8-act q8-attn
scope "$bench" "$NANBEIGE" 64 64 dflash2 "$DRAFT"
scope "$bench" "$MINICPM" 64 64 stream
scope "$bench" "$MINICPM" 64 64 warm-cpu
scope "$bench" "$MINICPM" 512 0 stream
AGX_MESA_DEBUG=shaders,shaderdb MESA_SHADER_CACHE_DISABLE=true scope "$bench" "$NANBEIGE" 64 16
AGX_MESA_DEBUG=shaderdb MESA_SHADER_CACHE_DISABLE=true scope "$bench" "$NANBEIGE" 64 16 packed
AGX_MESA_DEBUG=shaderdb MESA_SHADER_CACHE_DISABLE=true scope "$bench" "$MINICPM" 16 2 gpu stream
```

For the individual rounding controls omit one switch. For v1 build the example at `1e2b936` and omit all switches. The [llama.cpp source revision](https://github.com/ggml-org/llama.cpp/commit/330962f16de2aa57a27a5a7ba391675f29841302) was built in release mode with Vulkan and linked to the system shared Shaderc library. The source archive build banner inherited the enclosing oxe revision. For the MiniCPM5 control use the same commands with its file and `-ngl 16`. The Nanbeige model label said Q4_K Medium despite opening the same Nanbeige Q6_K file.

```sh
scope taskset -c 0-7 llama-bench -m "$NANBEIGE" -lm mmap -ngl 99 -p 64,512 -n 0 -r 2 -t 8 -b 512 -ub 512
scope taskset -c 4-7 llama-bench -m "$NANBEIGE" -lm mmap -ngl 99 -p 0 -n 64 -r 2 -t 4 -b 64 -ub 64
```

## Validation

The [complete CI run](https://github.com/oxstack/oxe/actions/runs/49365944390) passed. The [macos-15 ARM64 job](https://github.com/oxstack/oxe/actions/runs/49365944390/job/151925621507) passed the JIT tests, resident example Clippy and native release build on [65d4fc1](https://github.com/oxstack/oxe/commit/65d4fc1b51a6f56648ebbc900743ebd8166f1c8a). Local Linux cross-compilation stopped at the Apple assembler flags in sha2-asm. The native job provides the macOS build result. No macOS GPU inference or Adreno measurement is claimed.

Linux used Rust 1.100.1. The locked workspace test run had 1,661 passes, 110 ignored and zero failures. The tracked-tree scan found no SDK material or secrets. Formatting, workspace Clippy with warnings denied, the separate resident example and JIT Clippy checks, four JIT tests and both environment documentation tests passed. The shader test invokes spirv-val for Vulkan 1.3, including the cooperative and fallback variants. No new environment variable was added.
