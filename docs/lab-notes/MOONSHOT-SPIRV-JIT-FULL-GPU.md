# One Vulkan submission per target pass on Apple M2

14 December 2026 · experimental branch based on [d48e671](https://github.com/oxstack/oxe/commit/d48e6718201bed50e8339103b45d4ebd1aec68c3) · Linux aarch64 · Apple M2, 4P + 4E, 16 GiB unified RAM · G14G B0, Borealis, Vulkan 1.4.363 · Rust 1.100.1.

**Keep automatic placement on CPU.** This experiment tests how far removing intermediate queue waits gets us. It uses a private, approximate target with its own FP32 KV. No strict prefill, sampling, speculative acceptance, prefix reuse or disk state code calls it. The [previous hybrid](MOONSHOT-VULKAN-LLM-UNIFIED.md) actually recorded six FFN submissions for Nanbeige decode and two for MiniCPM5. Its measurements do not isolate synchronization as the sole cause of the slowdown.

## End-to-end results

All rates are tokens/s. PP64 and PP512 time whole prompts. TG64 is sustained greedy decode over 64 steps for oxe. The GPU did **one submission per token and one per whole prompt**, including PP512, but missed both speed targets. The CPU and resident measurements are single runs. The llama.cpp values are means and reported deviations from two trials.

| Model | Path | PP64 | PP512 | TG64 |
|---|---|---:|---:|---:|
| Nanbeige | oxe CPU | 74.74 | 58.74 | 7.50 |
| Nanbeige | oxe GPU JIT | 42.99 | 41.55 | 7.04 |
| Nanbeige | llama.cpp Vulkan | 80.43 ± 0.02 | 90.93 ± 0.02 | 9.65 ± 0.01 |
| MiniCPM5 | oxe CPU, one warm step | 11.87 | 123.36 | 7.18 |
| MiniCPM5 | oxe CPU, full warmup | 112.38 | 125.47 | 23.80 |
| MiniCPM5 | oxe GPU JIT, lossy compact | 9.89 | 9.88 | 5.64 |
| MiniCPM5 | llama.cpp Vulkan, 16 layers | 28.67 ± 17.51 | 156.94 ± 4.05 | 15.61 ± 8.63 |

The first MiniCPM5 CPU control had unusually low throughput. The separate `warm-cpu` control faults in the entire file-backed CPU mapping on four workers in 4 MiB chunks and warms every greedy step before resetting. Both CPU hashes stayed identical across the two conditions. This shows sensitivity to warmup and residency. The test does not separate their contributions. The llama.cpp MiniCPM5 control also varied widely. Neither GPU run beat the fully warmed CPU.

Nanbeige touches a logical 5,809,741,824 packed matrix bytes per decode token in the original GGUF layout, or 6,866,190,336 with the aligned GPU representation. This counts every layer twice and the head once, excluding embeddings, norms, scratch and KV. At 7.042 tok/s that is 40.91 or 48.35 GB/s respectively. Neither measures DRAM traffic. The loader, drivers and hardware caches can all affect physical reads.

For PP64 plus TG64, the host counted 67 submissions including two warmup calls. Nanbeige emitted 27 modules in 376 µs total. MiniCPM5 emitted 35 in 5.366 ms total. That second run averaged 153 µs per module, including host scheduling. The PP16 diagnostic emitted the same count in 814 µs. We did not separately time driver compilation, model load or upload, so there is no cold-start speed claim.

## Quality on the CPU trajectory

Replay starts from GPU KV after the same 64 prompt IDs. Each subsequent GPU call consumes the preceding **CPU** winner. Compare full-vocabulary logits after prefill and every step, 65 rows total. The maximum absolute difference covers all logits and the cosine is the lowest per-row cosine. The independent greedy run feeds each engine its own winner. Each hash covers 65 little-endian u32 IDs. The verify test scores the first eight CPU winners in one causal batch after discarding the GPU suffix. It counts scored rows per second, with no draft acceptance.

| GPU path | Max absolute error | Min cosine | Same-history top-1 | Verify8 top-1 | Verify rows/s |
|---|---:|---:|---:|---:|---:|
| Nanbeige | 3.5331345 | 0.987841 | 63/65 | 8/8 | 32.15 |
| MiniCPM5 compact | 4.686946 | 0.885461 | 60/65 | 6/8 | 9.38 |

| Model | Greedy SHA-256 |
|---|---|
| Nanbeige CPU | `e3257448e49c94456da1a0e471f42bb6e6a52650b5db56d7a69a8aff2f53375a` |
| Nanbeige GPU | `e6ce6824e0a0506ad070436439cecc2be43f563d0caef0e8fe252649b8c28e1b` |
| MiniCPM5 CPU | `1d047b3035a47fb07cff3ef88bdb7ae1279528c7f29afff9a5b4e877516b2044` |
| MiniCPM5 compact GPU | `46d95214a21b2b9db6a50607194be0e27aec4975ed6a7376ac53f8b6103363f1` |

Both hashes diverged from their CPU reference. On the separate PP512 run Nanbeige agreed on ID 825 with max absolute error 0.67573357. MiniCPM5 compact picked ID 130073 where CPU picked 242, with max absolute error 1.0515683.

## What runs on the GPU

The `resident` example enables only the `jit` backend in oxe-gpu. Its build and pipeline creation need no shader compiler executable. Rust emits little-endian SPIR-V 1.6 words, including the storage ABI, control flow, subgroup arithmetic, and shape constants. The Vulkan loader and Mesa still compile the modules to device code. A pipeline cache local to the context distinguishes dimensions, format, operation, tile and buffer layout. Format selection happens in Rust. The subgroup size comes from the physical device. The shader uses a literal workgroup size matching one subgroup. K loops have constant trip counts, and attention still loops over the actual causal prefix. There is no claim of branch-free machine code.

The host checks two fixed model profiles and each tensor shape and packed size. It uploads each physical weight once to host-coherent device-local memory. The context bounds scratch to 64 rows, FP32 KV to 512 positions and verification to 64 rows. Larger prompt chunks reuse scratch within one command buffer. Decode and prefill publish the last row of logits. Verification publishes all rows. Only IDs enter and logits leave during inference. The CPU finds the winner, so readback costs four bytes **per vocabulary entry**. Every forward records one command buffer, calls `queue_submit` once and waits once on a fence. Compute barriers between dispatches still serialize work. The example checks the submit delta over the timed greedy path. A discarded suffix can be overwritten after truncating the private context.

- Embedding lookup, attention norm, separate Q/K/V projections, fused rotation and KV append, causal grouped-query attention with online softmax, optional sigmoid attention gate and O projection all run on device. Nanbeige uses adjacent RoPE pairs. MiniCPM5 uses split halves.
- Each post-attention RMSNorm adds the O residual. Gate and up share activation loads and write only SwiGLU to scratch. The next norm adds down projection. Nanbeige runs 44 logical layers over 22 sets of weights with distinct KV and a norm between passes. Its LM head is Q8_0.
- MiniCPM5 has a leading dense block. Subsequent layers project 160 router logits, select 16 experts by biased sigmoid, normalize the original probabilities with scale 3.66 and dispatch a panel per route plus the shared expert. The residual norm combines the outputs. This path does not sort or coalesce repeated experts across rows. Its LM head is Q6_K.
- The GPU does its own float reductions and uses float activations. The CPU uses different activation and KV formats. Even preserving every weight code cannot establish 0-ULP strict equivalence.

## Residency and accuracy limits

Borealis advertised one 8,201,961,472-byte heap. The original MiniCPM5 graph needs 9,193,884,544 bytes before Vulkan alignment. The first attempt returned `ERROR_OUT_OF_DEVICE_MEMORY`. The final loader checks the whole footprint first, then charges the actual allocation requirements. It also reserves 1.5 GiB from available host memory. These are diagnostic bounds on this host, with no service admission integration.

Peak process VmHWM sampled every 50 ms for the combined CPU-then-GPU runs was 6,759.0 MiB (PP64/TG64) and 6,582.9 MiB (PP512) for Nanbeige, and 8,623.8 MiB and 8,211.1 MiB for MiniCPM5. This includes mapped CPU weights and may omit driver allocations. It cannot be added to the GPU buffer sizes or treated as a service peak.

The explicit `compact` experiment keeps Q4_K scales and minima but stores three bit planes for each group of 32 routed codes. It reconstructs code `q` as `2 * floor(q / 2) + 0.5`. This changes the model. The run occupies 7,767,821,184 logical buffer bytes. None of its results qualify the original MiniCPM5 quantization for GPU use. Nanbeige takes 4,494,538,752 bytes. Its aligned Q6_K representation occupies 256 bytes per 210-byte block and retains every original code and scale. Eight Q8_0 blocks share a 16-byte header without changing size.

## Driver observations

With shader caching disabled, the PP16 and two-step decode diagnostic recorded the following Mesa shader statistics. Counts include driver variants. They cover the exercised shapes only.

| Graph | Shader reports | Peak GPRs | Max scratch | Max spills / fills |
|---|---:|---:|---:|---:|
| Nanbeige | 28 | 207 | 0 | 0 / 0 |
| MiniCPM5 compact | 37 | 167 | 0 | 0 / 0 |

The original MiniCPM5 float router dot unrolled 64 iterations, reaching 255 GPRs, 32 scratch and 8 spills / 8 fills. SPIR-V `DontUnroll` on that operation removed the spills. In the Nanbeige dump, AIR included `device_load u8:u9, ^r7.abs, xyzw` with four 32-bit destinations. Native code included `simd $r2, ^r2, fadd`. Adjacent decode lanes request consecutive 16-byte Q6_K records. These establish vector loads and 32-wide reduction, without proving fully coalesced DRAM transactions, peak utilization or optimality.

During tuning, an eight-row Nanbeige run with raw GGUF addressing gave 3.73 decode tok/s. Aligned Q6_K reached 6.91. For wide projections, giving each lane an output channel and reusing activation addresses across lanes raised the PP8 smoke result from roughly 10 to 34 tok/s. These short trials overlapped other builds. Use the sequential results above for comparisons. This implementation does not use the available KHR cooperative matrices. It still issues many barriers, expands weights inside dot loops and repeatedly loads activation tiles.

No direct AGX binary or DRM submission was attempted. This experiment found no supported native ISA input in the Vulkan interface it used. A separate native backend would need code generation, resource binding, memory management and synchronization. The dump gives no evidence that bypassing Mesa would recover the gap. On Adreno, query the actual width, validate generated modules and benchmark register pressure, storage limits and tile choices independently. Width 64 was validated offline only. Snapdragon defaults remain unchanged.

## Reproduction

Use the [installed GGUF identities](APPLE-M2-OXE-VS-LLAMACPP.json) for Nanbeige4.3-3B-Q6_K and MiniCPM5-15B-A2.5B-Q4_K_M. No draft model, server, tokenization or prefix store participates. The Rust driver uses consecutive IDs starting at 1024. Each paired run warms the prompt and one decode step when applicable, resets, then times the entire prompt from empty KV. A separate process handles each prompt size. TG64 starts after the 64-row prompt. CPU uses four P cores for both phases. CPU timing excludes copying logits to the quality fixture. GPU timing includes recording, submitting, fence wait, logits readback and CPU greedy selection during decode. Loading, repacking and initial pipeline creation are outside the timers.

Run each executable sequentially. Every measurement used a user scope with swap disabled. The CPU engine is released before the GPU target opens. The pilot command with no `compact` flag on MiniCPM5 diagnoses the native heap limit.

```sh
cargo test --locked -p oxe-gpu --features jit
cargo build --locked --release -p model --example resident --features resident
scope() {
    systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity "$@"
}
bench=target/release/examples/resident
scope "$bench" "$NANBEIGE" 64 64
scope "$bench" "$NANBEIGE" 512 0
scope "$bench" "$MINICPM" 64 64 compact
scope "$bench" "$MINICPM" 512 0 compact
scope "$bench" "$MINICPM" 64 64 warm-cpu
scope "$bench" "$MINICPM" 512 0 warm-cpu
AGX_MESA_DEBUG=shaders,shaderdb MESA_SHADER_CACHE_DISABLE=true scope "$bench" "$NANBEIGE" 16 2 gpu
AGX_MESA_DEBUG=shaders,shaderdb MESA_SHADER_CACHE_DISABLE=true scope "$bench" "$MINICPM" 16 2 gpu compact
```

The Linux ARM64 release example ran on this host. A cross-target check of oxe-gpu with the jit feature passed for aarch64-apple-darwin. The model example cross-check stopped in kernels-sys because the Linux host lacks macOS SDK headers. No macOS runtime or Adreno device was tested.

The module tests run `spirv-val --target-env vulkan1.3` for widths 32 and 64 when installed. Offline validation includes packed and wide matmuls, both reduction and per-lane output, routing, RoPE, norms and attention. The repack tests check code bits, scales and the compact rounding rule.

The [llama.cpp control](https://github.com/ggml-org/llama.cpp/commit/330962f16de2aa57a27a5a7ba391675f29841302) used a release build with GGML_VULKAN enabled and the build linked to system Shaderc 2026.4. The tarball was built under the oxe checkout, so its auto-generated build banner picked up the enclosing oxe commit. The source revision is the linked tarball. Its Nanbeige table labeled the file Q4_K Medium even though the actual projection formats in the Q6_K file were Q6_K and Q8_0. Its generator, PP and TG histories differ from the Rust driver. Set `NGL=99` for Nanbeige and `NGL=16` for MiniCPM5. The latter is partial offload. Two repetitions per shape.

```sh
scope taskset -c 0-7 llama-bench -m "$MODEL" -lm mmap -ngl "$NGL" -p 64,512 -n 0 -r 2 -t 8 -b 512 -ub 512
scope taskset -c 4-7 llama-bench -m "$MODEL" -lm mmap -ngl "$NGL" -p 0 -n 64 -r 2 -t 4 -b 64 -ub 64
```

## Validation

On Linux ARM64, the pinned toolchain passed formatting, workspace Clippy with warnings denied, and workspace tests (1,653 passed, 110 ignored, zero failures). Separate checks covered the opt-in resident example, Clippy with that feature, the combined GPU feature set, the three JIT and repacking tests and both environment documentation tests. The tracked-tree scan reported zero findings. No new runtime environment variable was added.
