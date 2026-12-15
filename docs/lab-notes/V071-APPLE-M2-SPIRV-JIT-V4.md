# Apple M2 Linux · direct SPIR-V 1.6 JIT v4

15 December 2026 · [experimental build](https://github.com/oxstack/oxe/commit/e1fbd9469c2a7d76e7fa6a6e947e3e009c5d2973) from [eb1f881](https://github.com/oxstack/oxe/commit/eb1f881b277e1c7ce7d947c89597c3a63024a97b). Apple M2 G14G B0, 4P + 4E, 16 GiB unified memory, Mesa Borealis Vulkan 1.4.363. [Run data, timings and SHA-256](V071-APPLE-M2-SPIRV-JIT-V4.json).

**Keep automatic selection off.** The server experiment requires a feature, a startup switch and a cold `:turbo` request. Strict and fast requests retain CPU prefill. The GPU prompt runs under Strict mode with pruning and relaxed acceptance disabled. The worker marks the entire result as approximate from position zero. Existing reuse limits exclude those rows from strict and fast sessions and both disk stores. The attached engine has a separate `spirv-v4` state identity.

## Whole-prompt throughput

Tokens/s from an empty logical cache. The resident example times recording, submission, fences and readback after one warm prompt. It asserts that both complete final logit vectors match. Input IDs start at 1024. oxe CPU uses the same IDs and four P cores with a 64-row microbatch. The llama-bench controls use their own inputs with eight cores, 512-row batches, mmap and 99/16 requested Vulkan layers for Nanbeige/MiniCPM5 respectively. The table uses isolated runs after local builds and tests finished. Each oxe entry is one observation. llama-bench reports mean ± deviation over two repetitions. The base checkout provided the v3 control.

| Model | Prompt | CPU | llama.cpp Vulkan | v3 | v4 | v4 submissions | v4 peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M | 512 | 111.95 | 85.55 ± 77.37 | 42.28 | **152.88** | 7 | 8.73 |
| MiniCPM5 | 2,048 | 102.61 | 139.31 ± 0.44 | — | **139.70** | 25 | 9.18 |
| Nanbeige4.3-3B Q6_K | 512 | 59.67 | 90.90 ± 0.10 | 98.76 | **105.51** | 1 | 7.42 |
| Nanbeige | 2,400 | 46.71 | 71.82 ± 0.02 | — | **76.25** | 1 | 7.42 |

MiniCPM5 PP512 improved 3.62× over the local v3 control and Nanbeige improved 6.8%. Neither reached the requested range. GPU and CPU chose 112 and 242 respectively for MiniCPM5 PP512. They agreed on 294 at PP2048 and on 825 and 13 for Nanbeige. These single predictions do not establish generation parity.

[Published v3](V071-APPLE-M2-SPIRV-JIT-V3.md) stopped at 512 positions and measured 40.77 tok/s for MiniCPM5 and 98.75 for Nanbeige. The [v0.7.0 HTTP summary](V070-APPLE-M2-VS-LLAMACPP.md) measured 156.03 tok/s on MiniCPM5 with DSpark (2,129 tokens) and 65.56 on Nanbeige with DFlash2 (2,414 tokens). Those workloads include different text, placement and engine settings. The earlier MiniCPM5 llama.cpp Vulkan PP512 control was 156.36 ± 3.39. The new PP512 control varied too widely to claim a win. The PP2048 difference falls within one llama-bench deviation.

## Where the time goes

- The [Metal graph](https://github.com/oxstack/oxe/tree/9711a52/crates/metal/src) inspired the histogram and packed arena handoff. Rust emits the SPIR-V words directly. Each selected route atomically reserves a rank. One subgroup scans 160 counts, rounds each nonempty bucket to 8, 16 or 32 rows and emits a tile map. Gate/up and down reuse the FP32 8×8×8 cooperative multiply path with native Q4_K and Q6_K strips. The next RMSNorm combines the weighted results in selection order. Atomic arrival order never determines the floating-point sum.
- Dense projections reuse decoded strips across up to 64 rows and 16 columns, including the aligned Q8_0 path. Fused gate/up caps the height at 32. Scratch holds 512 prompt rows and at most 64 rows of verification logits. A four-query, four-key SIMT32 attention tile shares 4 KiB of K/V across four subgroups. FP32 running maxima, masses and output numerators avoid a quadratic score buffer. Ragged batches can use the original one-query path.
- Nanbeige runs all prompt chunks in one submission. Borealis exposes 8,201,961,472 bytes in the unified Vulkan heap. The 8.49 GiB MiniCPM5 file alone exceeds that. Its last six MoE layers reuse one staging set. The host reads route IDs and copies selected weights at each staging boundary. PP512 takes seven submissions, down from 49, and PP2048 takes 25. A 64-row pilot reached 66.60 tok/s at PP512.
- The driver lacks host-pointer import, so Vulkan allocates the coherent CPU arena. A compute pass writes MiniCPM5 F16 keys and transposed, padded V or Nanbeige KV8 pairs of 34-byte blocks directly into it. CPU decode reads the same allocation after the fence. The graph uses separate FP32 history for GPU attention during prefill. Logits and optional hidden taps are copied to host buffers.

## Accuracy and handoff

The original-GGUF FP32 engine and final v4 graph each produced full vocabulary logits at every position of a 16-token sequence (IDs 1024–1039). Top-1 matched 16/16 for each model. Maximum KL(reference ‖ GPU) was 4.97 × 10⁻⁸ on Nanbeige and 2.24 × 10⁻¹⁰ on MiniCPM5. This short check covers the GPU graph before CPU handoff. It does not establish long-context accuracy. A separate GPU fixture checks causal V averages, signed KV8 blocks, transposed F16 values and odd-tail padding.

The isolated parity harness starts each run with the same 512 GPU-prefilled IDs. It compares ordinary CPU greedy decode with strict speculative CPU decode, with two runs per configuration. SHA-256 covers the first prediction and 64 more token IDs as little-endian u32. Rates below use the second run and include any extra verified outputs of the final block.

| Model | Plain TG | Draft TG | SHA-256 |
|---|---:|---:|---|
| MiniCPM5 + DSpark | 9.27 | 8.49 | `167a5dfbe9c8aec5644edc5146e853b88c51f1eb449f2d26c3226a285e7d92ff` |
| Nanbeige + DFlash2 | 7.29 | 14.02 | `50ba06c8b6933239464e0157eeee5e605b7544e291b494b76bfc1a2a503373bc` |

## Live HTTP

Loopback `/completion` used IDs 1024–1535, temperature zero, 16 outputs, prompt caching disabled, CPU speculation disabled and a 1,024-token context. Timings come from the server. HTTP runs include GPU command recording and KV packing. The initial GPU upload occurs before the listener opens.

| Model and request | PP512 | TG16 | Token SHA-256 |
|---|---:|---:|---|
| MiniCPM5 turbo, first | 91.99 | 7.90 | `375e2e99e914bf767e7cf42a8ba3295f22cc0b5c7c46d0eb51d23bfe4c751b0f` |
| Nanbeige turbo, first | 103.55 | 4.36 | `7b1960448375cfdf90a22189879b9370d2df5c103c223222fcc5d33f8c2b9148` |
| Nanbeige turbo, repeat | 105.17 | 7.83 | `7b1960448375cfdf90a22189879b9370d2df5c103c223222fcc5d33f8c2b9148` |
| Nanbeige strict CPU after turbo | 61.87 | 7.83 | `04d5fdf334165fabb9c529da7e0db9e9472904d25d138a38792b8007fdb3e224` |

The first MiniCPM5 dual-resident trial read over 54 GB from disk before completing one decode run. We stopped it. The revised server exports MiniCPM5 KV as a Linux DMA-BUF after the fence, maps it for CPU access and destroys the Vulkan device to release cached allocations. A subsequent cold GPU prompt pays a fresh upload. Plain PP512 fell from 89.88 to 28.88 tok/s on that second call and DSpark fell from 88.14 to 28.39. Decode performance and reload costs preclude automatic selection.

All 299 AGX reports collected from v4 throughput, parity and HTTP runs showed zero scratch, spills and fills. The highest reported register counts were 231 on MiniCPM5 and 199 on Nanbeige. Across the recorded scopes, peak process RSS was 10.10 GiB, maximum cgroup charge was 10.66 GiB and peak cgroup swap was 0 B. Host swap was enabled outside these scopes. RSS and cgroup charges account for different mappings.

## Reproduction

Use the [model identities](APPLE-M2-OXE-VS-LLAMACPP.json) and [llama.cpp build](MOONSHOT-SPIRV-JIT-V2.md#reproduction) from v3. Run each workload separately. Add `AGX_MESA_DEBUG=shaderdb MESA_SHADER_CACHE_DISABLE=true` to inspect freshly compiled shaders.

```sh
scope() {
    systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=13G -p SendSIGKILL=no -p TimeoutStopSec=infinity "$@"
}
cargo build --locked --release -p model --features resident,f32-reference --example resident
cargo build --locked --release -p server --features resident --bin oxe-server --example resident_parity
bench=target/release/examples/resident
scope "$bench" "$NANBEIGE" 512 0 gpu
scope "$bench" "$NANBEIGE" 2400 0 gpu
scope "$bench" "$MINICPM" 512 0 stream gpu
scope "$bench" "$MINICPM" 2048 0 stream gpu
scope llama-bench -m "$NANBEIGE" -lm mmap -ngl 99 -p 512,2400 -n 0 -r 2 -t 8 -b 512 -ub 512
scope llama-bench -m "$MINICPM" -lm mmap -ngl 16 -p 512,2048 -n 0 -r 2 -t 8 -b 512 -ub 512
scope "$bench" "$MODEL" 512 0 warm-cpu
scope env OXE_KV_TYPE=f16 OXE_WEIGHTS=file "$bench" "$MODEL" 16 0 proof
export OXE_SPIRV_RESIDENT=1 OXE_WEIGHTS=file OXE_THP=0
scope target/release/examples/resident_parity "$MODEL"
scope target/release/examples/resident_parity "$MODEL" "$DRAFT"
scope target/release/oxe-server --model "$MODEL" --alias lab --turbo-alias lab:turbo --ctx-size 1024 --ubatch-size 512 --oxe-cpus 4-7 --no-idle-reprefill --spec-type none
```

POST to `/completion` with `model` set to `lab:turbo`, `prompt` set to the integer array 1024 through 1535 inclusive, `temperature=0`, `n_predict=16`, `ignore_eos=true`, `cache_prompt=false` and `return_tokens=true`. Repeat on Nanbeige, then select `lab` for strict CPU prefill. The server logs the actual GPU row count. For both longer CPU controls, substitute the corresponding prompt length in the `warm-cpu` command. For v3, build the resident example with `--features resident` at the base commit and repeat the two PP512 GPU commands.
