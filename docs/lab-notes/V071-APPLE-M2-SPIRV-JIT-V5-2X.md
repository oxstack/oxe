# Apple M2 Linux · SPIR-V 1.6 JIT v5

15 December 2026 · Apple M2 G14G B0, 4P + 4E, 16 GiB unified RAM, Mesa Borealis. The [v4 control](V071-APPLE-M2-SPIRV-JIT-V4.md) used the same device and model files. This is a lab experiment. Neither model qualifies for automatic selection.

**The 2× target was missed.** The biggest gain was Nanbeige PP2400, up 8.8% over v4. MiniCPM5 PP2048 fell from 25 to six submissions, but short prefill, repeated weight uploads and decode remain obstacles. Leave `OXE_SPIRV_RESIDENT` unset or set it to `0` for CPU prefill.

[Initial measurements](https://github.com/oxstack/oxe/commit/ccb2e68a1e4a0aa7fa5254ea20d70270c709b198) · [Scratch reuse](https://github.com/oxstack/oxe/commit/73b98987bba80c5ae90058550cf9a46929f2d9f7) · [Run data and SHA-256](V071-APPLE-M2-SPIRV-JIT-V5-2X.json)

## Whole-prompt throughput

The initial suite ran one workload at a time. Each throughput row times one empty-cache prefill after warm-up, including command recording, any staging, fences and readback. CPU and llama.cpp columns are the [previous controls](V071-APPLE-M2-SPIRV-JIT-V4.json), with different llama-bench input IDs. Units are tokens per second.

| Model | Rows | oxe CPU | llama.cpp Vulkan | v4 | v5 | v5 submits per prompt | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 512 | 111.95 | 85.55 ± 77.37 | 152.88 | 143.81 | 7 | 8.68 |
| MiniCPM5 | 2,048 | 102.61 | 139.31 ± 0.44 | 139.70 | 146.24 | 6 | 9.00 |
| Nanbeige | 512 | 59.67 | 90.90 ± 0.10 | 105.51 | 107.37 | 1 | 6.75 |
| Nanbeige | 2,400 | 46.71 | 71.82 ± 0.02 | 76.25 | 82.93 | 1 | 7.41 |

MiniCPM5 lost 5.9% at PP512 versus v4. At PP2048 it gained 4.7% and beat the recorded llama.cpp mean by 5.0%. An earlier PP2048 replay measured 148.24. Nanbeige gained 1.8% and 8.8% over v4. Its PP512 attention profile was 367 ms. Projection kernels still dominate. None of these measurements establishes a 2× win.

All four final vectors repeated exactly on the same device. The new schedule also matched every final logit from sequential calls of at most 512 rows for both PP2048 and the 513-row boundary case (142.92 tok/s). The latter exercises the single-row tail. These comparisons cover schedule equivalence with the same shaders. They do not establish agreement with CPU prefill. MiniCPM5 still chooses token 112 at PP512, where the earlier CPU control chose 242.

## What changed

MiniCPM5-15B-A2.5B Q4_K_M has 28 layers. A local Vulkan capability query with ash returned one 8,201,961,472-byte heap. Both memory types were device-local, host-visible and coherent. One was also host-cached. DMA-BUF and external memory FD were available. Host pointer import was absent. The coherent allocations already used by v4 count against this same heap. DMA-BUF export lets CPU decode keep KV alive after the GPU device is destroyed. It does not turn the 8.49 GiB GGUF mapping into a Vulkan allocation.

For prompts above 512 rows, v5 fills the first tail layer's slot before submission and runs every chunk through that layer. At the next router it saves only the residual and normalized input, indexed by absolute position. Chunks resume in causal order after the fence and the next upload. The two FP32 planes reuse the dead logits region, adding 8.125 MiB to the arena. Each of the six staged layers now uploads once per prompt, including all 160 experts. PP2048 needs six submissions instead of 25. Short prompts keep selective staging after router readback. GPU weight reload on a new cold MiniCPM5 server prompt remains necessary.

A single 32-lane subgroup now keeps four queries and a four-key tile in registers. It shares K and V across those queries without the two workgroup barriers per key tile. Each query retains its own FP32 online softmax and causal mask. The existing single-row path covers ragged batches. The MoE combine order, FP32 cooperative matrix arithmetic and CPU speculative verifier are unchanged.

## Experiments discarded

Nanbeige4.3-3B Q6_K on 512 consecutive input IDs. These are exploratory single observations and some overlapped compilation. The retained graph uses the existing lossless vector layout.

| Change | Observed tok/s | Observation |
|---|---:|---|
| Local v4 | 105.48 | Gate/up and down accounted for about 61% of profiled GPU time |
| Q6_K to signed byte quartets with FP32 scales, weights as cooperative A | 89.53 | Passed one-hot projections, transposed activation loads |
| Same codes, weights as cooperative B | 84.06 | Passed one-hot projections, increased buffer footprint from 5,427,769,220 to 6,162,689,924 bytes |
| Register attention with FP32 projection inputs | 107.33 | PP512 attention fell from 453 to 371 ms |
| Register attention with 32-column unpaired projections | 106.82 | No sustained advantage established |
| Register attention with FP16 matrix operands and FP32 accumulation | 103.93 | Explicit casts after FP32 unpack, repeated final logits matched within this variant |

The FP16 variant did not advance to KL or speculative tests. We did not implement concurrent CPU expert execution or fuse the full expert down projection. The current gate/up tile computes only 16 intermediate channels. A down projection needs all 512, so fusion would require a new reduction or repeated gate/up computation. No measurement here isolates a specific llama.cpp shader as the bottleneck. Its MiniCPM5 control requested only 16 Vulkan layers. Its PP512 variance and the earlier 156.36 tok/s result make the low two-run mean unsuitable as a promotion threshold.

## Numerical accuracy and decode

The original-GGUF FP32 reference and GPU agreed on all 16 top-1 predictions for IDs 1024–1039. Maximum KL(reference ‖ GPU) over the full vocabulary was 2.24 × 10⁻¹⁰ for MiniCPM5 and 4.97 × 10⁻⁸ for Nanbeige. This short test precedes KV export. The server keeps GPU prefill opt-in on cold `:turbo` requests and uses strict arithmetic for the prompt. The existing prefix taint starts at zero. The parity harness checks the attached engine's `spirv-v5` identity before and after handoff.

Two independent passes over the same prompt per process gave identical hashes, including the speculative versus plain comparison. Decode rates below are for the second run, in tokens/s. These checks use strict CPU verification after the same GPU prefill, without the HTTP turbo acceptance policy.

| Prompt | Plain | Speculative | SHA-256 of 65 token IDs |
|---|---:|---:|---|
| MiniCPM5 576, DSpark | 7.83 | 9.73 | `5f6559a9db57bd367f200d74c7eb843d7f19653f9139aeb93ad0967ea37d6a2e` |
| Nanbeige 512, DFlash2 | 7.28 | 12.89 | `50ba06c8b6933239464e0157eeee5e605b7544e291b494b76bfc1a2a503373bc` |

MiniCPM5 DSpark prefill fell from 86.56 to 30.06 tok/s when the second cold request had to upload weights again. The 576-row case covers both checkpointing and draft taps. Its prompt differs from v4's 512-row run. Nanbeige DFlash2 was below the earlier 14.02 tok/s observation. Zero decode regression remains unproven.

## HTTP edit and memory

The [v0.7.0 warm edit](V070-APPLE-M2-VS-LLAMACPP.md) reuses 983 input tokens and generates 192. Its 85.38 tok/s strict result is a different workload from the sequential-ID test. We replayed the archived template and source slice with thinking disabled and temperature zero. In the same session, send a cold turbo request, a cached turbo repeat and two cached strict requests. Compare against a separate CPU-only strict process.

| Context | Cold turbo PP | Cold turbo TG | Warm turbo TG | Strict after turbo TG | Warm strict TG | CPU-only warm strict TG |
|---|---:|---:|---:|---:|---:|---:|
| 1,536 | 62.38 | 20.45 | 36.96 | 57.14 | 86.21 | 87.07 |
| 2,048 with scratch reuse | 63.03 | 17.87 | 46.22 | 56.08 | 79.09 | 87.91 |

In both runs the first strict request reused zero rows. The next reused 983. All strict assistant texts matched the independent CPU-only SHA-256. Cold and warm turbo texts differed. The 86.21 tok/s result therefore describes CPU reuse after strict re-prefill. It cannot be attributed to the GPU handoff. The two attached servers each used zero CPU ticks over five idle seconds. Loopback wall time minus server prompt and generation time ranged from 0.79 to 2.28 ms for the eight attached requests. This measures non-streaming chat only.

The initial 2,048-context trial with five draft taps failed the allocation guard. Once the attention output projection has consumed A, the FFN can reuse the retired attention scratch. The revised layout saves 21 MiB. This more than offsets the 8.125 MiB checkpoint extension, giving a net 12.875 MiB reduction on MiniCPM5 versus v4. The same 2,048-context request then succeeded under the unchanged budget.

After scratch reuse, MiniCPM5 PP2048 reached 146.49 tok/s in six submissions and Nanbeige PP512 reached 107.37 in one. Their logical buffer totals were 7,904,264,964 and 5,405,749,124 bytes respectively. All eight parity repeats reproduced the hashes above. Second-run plain and speculative decode rates were 7.89 and 9.90 for MiniCPM5, 7.30 and 13.92 for Nanbeige.

Across the recorded runs in the JSON, 691 AGX shader reports showed zero scratch, spills and fills. The maximum was 231 GPRs. Peak process RSS reached 9.72 GiB and peak cgroup charge reached 10.12 GiB. All measured scopes reported zero swap. Host swap was enabled outside the scopes.

## Reproduction

Use the [model hashes and archived chat prompt](APPLE-M2-OXE-VS-LLAMACPP.json). Run each workload separately. The CLI uses sequential IDs beginning at 1024. The parity example hashes the first 65 predictions as little-endian u32 and counts any additional verified tokens of the last block in the decode rate. The first parity prefill starts with weights uploaded. MiniCPM5's second prefill includes reloading after DMA-BUF handoff.

```sh
scope() {
    systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=13G \
        -p SendSIGKILL=no -p TimeoutStopSec=infinity "$@"
}
cargo test --locked -p oxe-gpu --features jit -- --include-ignored --test-threads=1
cargo build --release --locked -p model --features resident,f32-reference --example resident
cargo build --release --locked -p server --features resident --example resident_parity --bin oxe-server
export AGX_MESA_DEBUG=shaderdb MESA_SHADER_CACHE_DISABLE=true
bench=target/release/examples/resident
scope "$bench" "$NANBEIGE" 512 0 gpu profile
scope "$bench" "$NANBEIGE" 2400 0 gpu
scope "$bench" "$MINICPM" 512 0 stream gpu
scope "$bench" "$MINICPM" 2048 0 stream gpu
scope "$bench" "$MINICPM" 513 0 stream gpu
for model in "$NANBEIGE" "$MINICPM"; do
    scope env OXE_KV_TYPE=f16 OXE_WEIGHTS=file "$bench" "$model" 16 0 proof
done
export OXE_SPIRV_RESIDENT=1 OXE_WEIGHTS=file OXE_THP=0
parity=target/release/examples/resident_parity
scope "$parity" "$NANBEIGE"
scope "$parity" "$NANBEIGE" "$DFLASH2"
scope "$parity" "$MINICPM" --rows 576
scope "$parity" "$MINICPM" "$DSPARK" --rows 576
```

For HTTP use the archived `mini-spec-4-full` command with automatic placement, one sequence, depth seven, microbatch 1024, no idle re-prefill, the context shown above and the same environment as the parity runs. POST to `/v1/chat/completions` with one session ID, `stream=false`, `max_tokens=192`, `temperature=0`, `chat_template_kwargs.enable_thinking=false` and the archive's `edit` user prompt. Use `cache_prompt=false` once and true thereafter. For the CPU-only control restart with `OXE_SPIRV_RESIDENT=0` and send only the strict pair.
