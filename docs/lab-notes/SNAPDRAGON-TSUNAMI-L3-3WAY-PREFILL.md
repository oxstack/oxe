# MiniCPM5 cold prefill on Snapdragon X Plus

[PR #578 baseline](https://github.com/oxstack/oxe/commit/4e1bea07f649c38492175cdaddafa4abd2734c82) · [L3 implementation](https://github.com/oxstack/oxe/commit/50d6a458e7cac1256ad23dc04c4bc6c060b758aa)

**Experimental.** Three PDs held all 160 routed experts plus the shared expert per layer. HMX-only attention gave the highest rates on the rebased release build, 603.870 tok/s strict and 741.143 tok/s with W4A8. The 1,000 tok/s and CPU bitwise parity gates remain open. W4A8 changed the greedy winner. These measurements do not support enabling it by default.

## Fixture

Snapdragon X Plus, 32 GiB, Linux AArch64, eight CPU workers, Hexagon v73 and Adreno at 1107 MHz with the performance governor. MiniCPM5-15B-A2.5B Q4_K_M, context 8192, ubatch 4096, no speculation, idle reprefill or echo. Build the release server with `npu-prefill,npu-device`. Vulkan attention is included. Use attended FastRPC with the installed v73 skeleton and semicolon-separated DSP search directories.

Each sample used the first completions request in a fresh process. The prompt was 4096 synthetic token IDs from 4096 successive Python `randrange(1000, 30000)` calls after `random.seed(578)`. Temperature zero, 16 output tokens, five logprobs, zero cached tokens. Rates use 4096 divided by server prompt seconds. They exclude loading, packing and decode. The weight file can be warm. Background compilation overlapped some diagnostic runs. These single-fixture observations do not estimate typical quality or isolate a causal speedup.

Set `OXE_NPU_TRIPLE_MOE=1`, `OXE_DUAL_MICROBATCH=1`, `OXE_NPU_STRICT=1`, `OXE_BATCH_MAX_SEQS=1` and `OXE_TRIPLE_AUDIT=1`. Record `OXE_PF_TRACE`. Run separate processes for native strict and experimental fast with `OXN_W4A8_MOE=off` and `on` respectively. Fast request selection alone does not change the prepared weights. Prompt execution retains the strict scheduling policy. The explicit W4A8 weight experiment changes the arithmetic.

## Admission and baseline

| #578 configuration | PDs | Minimum slots per layer | Cold tok/s |
|---|---:|---:|---:|
| Strict auto, automatic backing | 2 | 93 | 456.436 |
| Strict auto, file backing | 3 | 161 | 473.679 |
| Strict only, file backing | 3 | 161 | 525.536 |
| Strict hybrid, file backing | 3 | 161 | 506.284 |
| Strict hybrid, file backing, CPU 150‰ | 3 | 161 | 530.273 |
| Fast W4A8 auto, file backing | 3 | 161 | 521.837 |
| Fast W4A8 hybrid, file backing, CPU 150‰ | 3 | 161 | 549.950 |

The automatic anonymous CPU weight copy competes with the DMA heap. Three 3456 MiB tiers plus the 4 GiB reserve require 14.125 GiB available after loading. The two-PD reproduction mapped 3168 and 3440 MiB, used 31 and 18 slots, and staged 208 of 1405 dispatched expert entries. The v73 skeleton advertised W4A8 and the dimensions passed. The off setting explained zero selected layers. This reproduces the earlier symptoms without establishing the exact memory pressure on any earlier run.

L3 keeps CPU weights file-backed for the triple experiment unless explicitly overridden. It retains the live memory checks, smaller-slab retries and command slot reserve. Large mappings still sometimes failed before smaller slabs succeeded. The initial probe can open one session and the model can subsequently admit three. The server now reports the final count and sums mapped bytes across PDs.

## Scheduling and numerical checks

Hybrid dispatch uses `OXE_NPU_ATTN=hybrid`. The CPU and GPU columns below give `OXE_NPU_ATTN_HYBRID_CPU_PERMILLE` and `OXE_NPU_ATTN_HYBRID_GPU_PERMILLE` as shares of uB causal work. The CPU slice now starts after the first submitted uA expert wave while the Vulkan request is outstanding. The remaining attention suffix runs on Hexagon. Each layer uses its owning PD. The three memory pools share a single HMX engine.

| Diagnostic build | GPU | CPU | Cold tok/s |
|---|---:|---:|---:|
| CPU reference, Vulkan disabled | — | — | 184.420 |
| Strict auto | default | default | 434.169 |
| Strict hybrid, triple disabled, file backing | default | 150 | 460.868 |
| Strict hybrid | default | 150 | 464.627, 497.332 |
| Fast W4A8 hybrid | default | 150 | 554.227, 539.497 |
| Strict hybrid | 250 | 100 | 523.894 |
| Fast W4A8 hybrid | 250 | 100 | 597.165 |
| Strict only | — | — | 550.626 |
| Fast W4A8 only | — | — | 709.443 |

The CPU used PFG. The model lacks Q/K normalization, so the engine downgrades explicit FA2X. Explicit FA2X also retains the 8192-position cutoff and disables automatic Vulkan selection. The installed SDK compiler ran through emulation. The existing DSP kernel already pipelines quantized dequantization when workers and scratch permit. No new lossless W8 path was demonstrated.

A temporary local probe captured the first prediction row before sampling. All 130560 logits were finite. KL values use full softmax in double precision and natural logs. The same strict hybrid split with the triple switch off and on produced identical FP32 bytes, also on repeat. CPU and strict hybrid generated identical 16-token response text. The CPU reference and strict hybrid both chose token 29294, but maximum absolute logit difference was 0.536571 and KL(CPU ‖ strict hybrid) was 0.004936 nats. **CPU 0-ULP failed.**

At CPU 150‰, W4A8 chose token 170 on both runs. First-token agreement with strict was 0/1 distinct prompts, with KL(strict ‖ W4A8) of 0.152644 nats. At GPU 250‰ and CPU 100‰ the corresponding KL was 0.158118. HMX-only strict chose 29294 but diverged from the CPU text during generation. HMX-only W4A8 had KL 0.156076 against HMX-only strict and 0.160274 against CPU. The sample size remains one prompt.

For the first CPU 150‰ run, native PDs mapped 3088/2896/3136 MiB in 27/14/14 slots with 30 hot slabs. W4A8 mapped 2688/2624/2624 MiB in 17/13/13 slots with 18 slabs. Both reported zero window slots and no host bank. The native path reported 1403/1403 zero-copy dispatched entries and W4A8 reported 3359/3359, with 4347/4347 slots resident across 27 layers. CPU expert work remains.

| Summed trace spans in ms | Strict | W4A8 |
|---|---:|---:|
| QKV and output projections | 837.5 | 825.7 |
| MoE waves | 1224.9 | 1173.4 |
| CPU expert tail | 2983.0 | 1172.2 |
| CPU attention middle | 909.6 | 888.6 |
| HMX attention suffix | 374.4 | 371.7 |
| Vulkan uB submit through wait | 4150.5 | 4106.5 |

Spans overlap. GPU spans include host wait scheduling and MoE spans are reconstructed at completion. The trace verifies dispatch order, without measuring simultaneous hardware occupancy. Both hybrid runs recorded 28 CPU middle slices, 28 Vulkan uB spans and 28 HMX attention calls.

## Release runs and shutdown

PR #578 merged during measurement. The diagnostic build and first release runs used the patch on the linked baseline. The linked implementation applies the same patch on the [merged base](https://github.com/oxstack/oxe/commit/d2b0503e4f9db5a0729f2795a68779f891c81614). The stable patch ID was `492c5b5f920d98a6fd7f97b9a643d7b5e8204b35` before and after rebasing. Only the diagnostic build included the temporary first-row capture.

| Rebased release, 4096 tokens | Strict tok/s | Fast W4A8 tok/s |
|---|---:|---:|
| Auto | 504.220 | 550.695 |
| HMX only | 603.870 | 741.143 |
| Hybrid, CPU 150‰ | 478.371 | 558.039 |
| Hybrid, GPU 250‰ and CPU 100‰ | 468.685 | 592.789 |

All eight requests used three PDs, 161 slots per layer, zero cached tokens, 16 output tokens and 100% zero-copy among the dispatched expert entries. The seven cases with corresponding local first-row captures reproduced the diagnostic response text and returned logprobs. Fast auto had no separate first-row capture. The extra CPU slice failed to beat HMX-only attention. The measurements support keeping the split manual.

Before rebasing, the release build reached 497.388 tok/s strict auto, 499.896 strict hybrid and 522.267 W4A8 hybrid at CPU 150‰, and 660.836 W4A8 only.

An additional pre-rebase experiment with `OXN_DOORBELL=on` and `OXE_NPU_RESIDENT_MOE=1` reached 640.308 tok/s with W4A8 only and 520.680 tok/s with W4A8 hybrid at GPU 250‰ and CPU 100‰. Both settings remain optional.

The server received SIGTERM and exited cleanly after each request. The audit sampled Linux DMA-BUF descriptor sizes after accelerator teardown, before process exit. All six pre-rebase and eight rebased release runs showed 0 B remaining. The system DMA heap backed the buffers. The kernel-wide buffer list was unavailable and free CMA fluctuated, so a system-wide 0 B leak remains unverified.
