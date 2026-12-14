# Direct SPIR-V 1.6 JIT v3 on Apple M2 Linux

14 December 2026 · v0.7.1 experiment from [1152358](https://github.com/oxstack/oxe/commit/11523586badf40ac8c5803eb2ece3df83f0ca016) · M2 G14G B0 (4P + 4E, 16 GiB unified), Borealis Vulkan 1.4.363.

**Keep strict execution on CPU.** The resident example owns its FP32 KV and never exports it to the engine, prefix cache, sampler or server. Nanbeige matched the CPU's PP512 winner, but diverged during generation. Neither model passed greedy parity.

## Whole-prompt throughput

Rates in tokens/s from empty logical KV. The four-P-core oxe CPU runs use the same ID sequence as the JIT. The llama-bench controls use their own prompts and report two-repetition means and deviations.

| Model and backend | PP64 | PP512 | TG64 |
|---|---:|---:|---:|
| Nanbeige4.3-3B Q6_K CPU | 70.23 | 60.09 | 7.52 |
| Nanbeige v2 aligned | 101.10¹ | 93.49 | 7.91¹ |
| Nanbeige v3 aligned | 106.96 | 98.75 | 7.91 |
| Nanbeige llama.cpp Vulkan, 99 requested | 80.53 ± 0.01 | 90.99 ± 0.00 | 9.58 ± 0.01 |
| MiniCPM5-15B-A2.5B Q4_K_M CPU | 140.47 | 126.88 | 26.53 |
| MiniCPM5 v2 streamed¹ | 10.01 | 10.28 | 4.85 |
| MiniCPM5 v3 streamed | 41.87 | 40.77 | 12.24 |
| MiniCPM5 llama.cpp Vulkan, 16 requested | 24.28 ± 17.06 | 156.36 ± 3.39 | — |

¹ [Published v2 controls](MOONSHOT-SPIRV-JIT-V2.md). Other numbers are local reruns. MiniCPM5 v3 reached 3.97× its published v2 PP512 rate but still trailed CPU. TG64 follows PP64 for oxe. MiniCPM5 CPU PP64 and TG64 use a full warmup. The llama.cpp TG64 run starts separately. Nanbeige v3 PP512 is the median of 98.75, 98.77, 98.73 tok/s, 5.6% above the local v2 run. All other oxe entries are single observations.

The CPU DFlash2 companion with the GPU target generated 9.79 tok/s over 64 steps (35/203 proposals accepted). It matched GPU-only greedy output on this prompt. An earlier run reached 9.75 tok/s with the same hash. The different llama-bench history and failed CPU parity preclude a strict decode win.

The [v0.7.0 server comparison](V070-APPLE-M2-VS-LLAMACPP.md) measured MiniCPM5 strict at 156.03 tok/s on a 2,129-token summary and 85.38 tok/s generating a warm edit. The JIT context stops at 512. Those server figures use different prompts, microbatches and thread placement. This experiment excludes HTTP, tokenization and load time.

## What changed

- Rust emits SPIR-V words directly. The existing capability probe requires a 32-lane compute subgroup, the Vulkan memory model and FP32 8×8×8 cooperative multiply-add. The JIT needs no runtime GLSL compiler. Dense projections reuse unpacked strips across token rows. A single projection stores row-major fragments directly to the destination.
- Q4_K now reads a 16-byte vector at the correct nibble phase and shares one decoded scale and minimum across 16 weights. Native 210-byte Q6_K retains its two-byte alignment and signed group scales. Routed experts reduce independent 16-weight strips across lanes because tokens can choose different experts. The streamed MiniCPM5 path keeps the original expert bytes, including in the six tail layers. There is no three-bit conversion.
- Nanbeige retains the [v2](MOONSHOT-SPIRV-JIT-V2.md) aligned Q6_K and Q8_0 layouts. The 512-token run records eight 64-row chunks in one submission. MiniCPM5 needs 49 submissions because of host staging. A combined 64×16 gate/up loop hit 255 GPRs, 120 bytes scratch and 17 spills plus 17 fills on AGX. A separate-loop 64-row gate/up pilot dropped PP512 to 86.31. The retained gate/up tile is 32×16, with at most 512 shared FP32 elements per projection.

## Correctness and memory

SHA-256 over 65 little-endian u32 predictions from independent greedy runs, including the first prediction after PP64. For same-history top-1, the GPU consumes previous CPU winners after its own prefill. Each comparison checks the entire logit row.

| Model | CPU SHA-256 | GPU SHA-256 | Replay top-1 | Max absolute logit difference |
|---|---|---|---:|---:|
| Nanbeige | `e3257448e49c94456da1a0e471f42bb6e6a52650b5db56d7a69a8aff2f53375a` | `e6ce6824e0a0506ad070436439cecc2be43f563d0caef0e8fe252649b8c28e1b` | 63/65 | 3.5333939 |
| MiniCPM5 | `1d047b3035a47fb07cff3ef88bdb7ae1279528c7f29afff9a5b4e877516b2044` | `c8bbeb2204b233565e0e98488f5d331ee4696789c1fe67d1ede4ff4f0ac80078` | 62/65 | 3.792677 |

PP512 compares just one prediction. Nanbeige chose 825 on both paths. MiniCPM5 chose 242 on CPU and 112 on GPU. Quantized CPU activations, KV representation and reduction order can all affect logits. The one-hot GPU test separately checks every native Q4_K and Q6_K position across two blocks for 1, 8, 32 and 64 rows.

The benchmark scopes used `MemorySwapMax=0` and reported zero `memory.swap.peak`. The OS had swap enabled outside the scopes. Logical Vulkan buffers were 4,494,538,752 bytes for Nanbeige and 7,605,291,904 for MiniCPM5. Peak RSS and cgroup charges include different mappings and cannot be added.

| PP64 + TG64 paired run | Peak RSS (GiB) | Cgroup peak (GiB) | Shader reports | Peak GPRs |
|---|---:|---:|---:|---:|
| Nanbeige | 6.59 | 6.77 | 49 | 199 |
| MiniCPM5 | 9.02 | 10.30 | 59 | 231 |

Both runs include Verify8 and Verify16. All reported shaders had zero scratch, spills and fills on this driver.

## FLUX.2 and transfer

The new Klein 4B fixture ran both single-stream Q8_0 projections with synthetic inputs and weights. After warmup, 24 batches of 64 rows took 238.46 ms for K=3072, N=27648 and 105.90 ms for K=12288, N=3072. These times include embedding, full readback and exact output checks. The fixture measures two linear projections without a denoising loop or checkpoint.

The [existing Vulkan VAE](V070-VULKAN-IMAGE-PROD.md#flux2-decoder) uses separately compiled convolution shaders. On random fixture weights, 512² took 5.82 s CPU and 3.76 s Vulkan. At 1024² the same comparison took 30.12 s and 21.68 s. Both sizes matched every float and RGB byte. No VAE code changed.

For Metal V3, test independent tile heights for single projections and fused gate/up. Two live accumulator banks changed the spill threshold here. Preserve GGUF scales and reuse each decoded strip before fetching more weights. On Snapdragon, probe subgroup width and supported matrix types first. The 16-value strip layout can be tested with subgroup reduction independently of cooperative matrix support. Keep routed experts separate until grouping by expert repays the indexing and synchronization cost. No Metal or Adreno speedup is inferred.

## Reproduction

The live runs used Rust 1.99.1. Use the [GGUF identities](APPLE-M2-OXE-VS-LLAMACPP.json) and [v2 build instructions](MOONSHOT-SPIRV-JIT-V2.md#reproduction) for llama.cpp at [330962f](https://github.com/ggml-org/llama.cpp/commit/330962f16de2aa57a27a5a7ba391675f29841302) with system Shaderc. The archive reports an unknown build and labels the Nanbeige Q6_K file Q4_K Medium. Run each command separately. Prompt IDs start at 1024. After one warm prompt and optionally one decode step, reset logical KV. GPU timings include recording, submission, wait and readback. DFlash2 timing starts after prompt setup.

```sh
scope() {
    systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity "$@"
}
cargo build --locked --release -p model --features resident --example resident
bench=target/release/examples/resident
scope "$bench" "$NANBEIGE" 512 0
scope "$bench" "$NANBEIGE" 64 64
scope "$bench" "$NANBEIGE" 64 64 dflash2 "$DRAFT"
scope "$bench" "$MINICPM" 512 0 stream
scope "$bench" "$MINICPM" 64 64 stream
scope "$bench" "$MINICPM" 64 64 warm-cpu
scope taskset -c 0-7 llama-bench -m "$NANBEIGE" -lm mmap -ngl 99 -p 64,512 -n 0 -r 2 -t 8 -b 512 -ub 512
scope taskset -c 0-7 llama-bench -m "$MINICPM" -lm mmap -ngl 16 -p 64,512 -n 0 -r 2 -t 8 -b 512 -ub 512
scope taskset -c 4-7 llama-bench -m "$NANBEIGE" -lm mmap -ngl 99 -p 0 -n 64 -r 2 -t 4 -b 64 -ub 64
scope cargo test --locked -p oxe-gpu --features jit -- --include-ignored --test-threads=1 --nocapture
scope cargo test --locked -p image-vae --lib vulkan_decode_parity -- --ignored --nocapture
```

For shader reports prefix the scope call with `AGX_MESA_DEBUG=shaderdb MESA_SHADER_CACHE_DISABLE=true`. Append `gpu` to skip CPU replay for repeat PP512 runs.
