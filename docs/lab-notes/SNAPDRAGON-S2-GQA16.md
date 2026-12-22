# Adreno GQA16 workgroup indexing

## Device check

On Snapdragon X Elite with Adreno X1-85 and Mesa Turnip, both mixed GQA16 and storage-only GQA16 returned `out[0] = 0.0` for an expected `0.5`. The embedded FP32 pipeline passed. The fixture uses one key and two KV heads, so every head must reproduce its V channels exactly.

A diagnostic build of each attention shader wrote subgroup information at four workgroup-local indices. The table shows the values with the attention workload in place. An isolated shader that only queried subgroup IDs instead ran with 128 lanes.

| Local index | Reported subgroup size | Subgroup ID | Invocation within subgroup | Old computed index |
|---:|---:|---:|---:|---:|
| 0 | 128 | 0 | 0 | 0 |
| 64 | 128 | 1 | 0 | 128 |
| 128 | 128 | 2 | 0 | 256 |
| 192 | 128 | 3 | 0 | 384 |

The old product of subgroup ID and reported size plus the lane ID skipped teams and indexed past the shared probability array. Using `gl_LocalInvocationIndex` keeps all 256 threads in bounds. Both pipelines passed the unchanged exact comparison after this one GLSL change. The 16-lane shuffle reductions still rely on contiguous local lanes on Adreno. Rebuild all four modules with `sh crates/model/shaders/compile.sh`.

## Numerical checks

Run `cargo test -p model --lib gqa16 -- --nocapture --test-threads=1` with `OXE_VK_ATTN_F16` set to 0 and 1. Check for an active mixed pipeline in the second run. These are synthetic MiniCPM5 attention tensors with 32 query heads, two KV heads, 128 channels and 41 trailing causal queries. Each comparison covers all query outputs. The independent reference accumulates in FP64. FP32 cosine rounded to 1.0000000000 in all eight cases.

| Keys | Mixed cosine | Mixed max absolute error | Gated mixed cosine | Gated mixed max absolute error |
|---:|---:|---:|---:|---:|
| 64 | 0.9999997139 | 3.734507e-3 | 0.9999997129 | 2.626330e-3 |
| 512 | 0.9999992730 | 2.115399e-3 | 0.9999992753 | 1.546301e-3 |
| 2048 | 0.9999990207 | 1.337081e-3 | 0.9999990229 | 1.083463e-3 |
| 4096 | 0.9999989485 | 9.564087e-4 | 0.9999989431 | 6.983727e-4 |

Mixed products exceeded the FP32 absolute error bound of 2e-4. The test keeps that bound for FP32 and checks a separate 5e-3 regression ceiling for mixed products. Both require finite outputs and cosine at least 0.99999. These kernel checks alone cannot establish greedy decoding parity.

## Cold prefill

Snapdragon X Elite, 12 workers, 32 GiB, Linux AArch64, Adreno X1-85 at 1,250 MHz with the performance governor and Hexagon v73. MiniCPM5-15B-A2.5B Q4_K_M, F16 KV, 8192 context, 4096 ubatch. The release server used the npu-device feature and a temporary local capture at sampler entry. Each process served one temperature-zero completions request with up to 16 output tokens and five logprobs. Speculation, prompt cache, idle reprefill and echo were disabled. The weight cache was warm. Python random seed 578 generated 4096 token IDs with randrange(1000, 30000).

The forward pass used the table order, FP32 then mixed within each setting. The reverse pass reversed both orders. Each request reported 4096 prompt tokens and zero cached tokens. Both modes used strict request scheduling. W4A8 changes expert arithmetic. Set `OXE_DUAL_MICROBATCH=1`, `OXE_BATCH_MAX_SEQS=1`, `OXE_TRIPLE_AUDIT=1`, `OXE_NPU_TRIPLE_MOE=1`, `OXE_NPU_STRICT=1` and `OXE_VK_ATTN=1`. Vary `OXN_W4A8_MOE` (off/on), `OXE_NPU_ATTN` (auto/hybrid) and `OXE_VK_ATTN_F16` (0/1).

Vulkan ms sum all `vk_attn_*` submit-to-wait spans in `OXE_PF_TRACE`. They include host scheduling and may overlap other work. Rates use server prompt time. Logit comparisons use all 130560 finite first-prediction logits at the same prompt boundary. Match counts compare greedy token IDs position by position over the common length of the two independently generated continuations, including the stopping prediction.

| Setting | Pass | Spans 0/1 | FP32 ms | Mixed ms | FP32 tok/s | Mixed tok/s | Cosine | Max abs | IDs matched |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Strict auto | Forward | 56/56 | 3976.638 | 11397.059 | 732.797 | 370.537 | 0.9963753822 | 0.80391383 | 7/16 |
| Strict auto | Reverse | 56/56 | 3696.640 | 11589.022 | 827.505 | 381.041 | 0.9963753822 | 0.80391383 | 7/16 |
| Strict hybrid | Forward | 56/56 | 3618.580 | 11550.357 | 829.004 | 379.587 | 0.9963753822 | 0.80391383 | 7/16 |
| Strict hybrid | Reverse | 56/56 | 3697.493 | 11596.335 | 826.827 | 378.126 | 0.9963753822 | 0.80391383 | 7/16 |
| W4A8 auto | Forward | 56/56 | 3400.592 | 11525.576 | 884.647 | 386.425 | 0.4449192710 | 7.92207921 | 0/7 |
| W4A8 auto | Reverse | 56/56 | 3420.801 | 11673.252 | 879.735 | 383.475 | 0.9968018683 | 0.65914798 | 9/16 |
| W4A8 hybrid | Forward | 56/56 | 3636.269 | 11742.032 | 821.034 | 386.126 | 0.9968018683 | 0.65914798 | 9/16 |
| W4A8 hybrid | Reverse | 56/56 | 3341.520 | 11732.620 | 889.794 | 384.648 | 0.9968018683 | 0.65914798 | 9/16 |

Greedy IDs by run (expert switch, attention policy, FP16 flag, pass)

- off-auto-0-1, off-auto-0-2, off-hybrid-0-1, off-hybrid-0-2 → `29294 133 41636 37101 47461 20541 170 256 170 256 170 256 170 256 170 256`
- off-auto-1-1, off-auto-1-2, off-hybrid-1-1, off-hybrid-1-2 → `29294 118 36367 37101 170 256 170 118 170 140 170 137 170 118 170 140`
- on-auto-0-1, on-auto-0-2, on-hybrid-0-1, on-hybrid-0-2 → `170 118 170 137 29673 49551 125 170 256 170 118 170 137 29673 49551 125`
- on-auto-1-1 → `2188 39879 292 569 35 51 130073`
- on-auto-1-2, on-hybrid-1-1, on-hybrid-1-2 → `170 118 170 137 29673 49551 277 170 135 170 256 170 118 170 137 29673`

## Decision

Keep FP32 as the default. All runs admitted three sessions with 161 hot slots per layer. W4A8 enabled 27 layers. The mixed shader passed the exact device check but was slower in every pair and changed every continuation. Strict runs first diverged on prediction two. The forward W4A8 auto mixed run stopped at prediction seven and had a different first winner. Its cause remains unresolved. All other settings repeated the same first logit row byte for byte across passes, including every FP32 baseline. One synthetic prompt cannot establish general quality or attribute the outlier to a particular kernel.
