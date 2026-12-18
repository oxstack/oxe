# Yoga Slim 7x · PR #317 on Snapdragon X Elite

Three paired passes on Linux aarch64, 32 GiB installed. Main `22d9b79cdce25fc3bfa121267ab152344378fa92` and candidate `42fde10de0f9db15edcaf5f265724e16d049ab38` ran in AB, BA, AB order. Each pass used a fresh release server with flash-npu-device, isolated state and prefix directories, strict mode, reasoning off and idle reprefill disabled. Each idle check sampled process ticks for two seconds. All servers measured 0.00% idle CPU before and after requests and 0 B peak cgroup swap.

Qwen4-35B-A3B UD-Q4_K_S, 20,480 context. Rebased from 5eb87540. The native exhaustive test passed all 2³¹ sign-bit-set inputs against glibc 2.43 in 1.59 s (141.634 s including build). The FG_PF_PHASE_ATTN counter in pf_attn.cpp stayed at zero. Qwen4 uses separate GQA code in flash_graph.cpp. No phase speedup can be inferred. Warm means a second related request in the same process, with zero prompt KV hits. The sampled turn used temperature 0.7 and seed 317. Only greedy turns support exactness receipts.

Rates are medians in tok/s. Prefill covers the whole prompt. Decode uses up to 128 tokens, or 32 after long prompts. Warm edit appends a comment to the same test file. Positive change means faster.

Model | Metric | Main | PR | Change
---|---|---:|---:|---:
Qwen4 | 4K prefill | 192.4113 | 190.6452 | -0.918%
Qwen4 | 4K decode | 32.7768 | 32.6227 | -0.470%
Qwen4 | 16K prefill | 174.5115 | 174.4050 | -0.061%
Qwen4 | 16K decode | 56.9104 | 56.8322 | -0.137%
Qwen4 | Prose decode | 32.0851 | 32.6030 | +1.614%
Qwen4 | Code decode | 35.6044 | 31.9750 | -10.194%
Qwen4 | Cold decode | 68.2501 | 65.6364 | -3.830%
Qwen4 | Warm decode | 93.9886 | 94.5738 | +0.623%
Qwen4 | Sampled decode | 28.0254 | 30.8489 | +10.075%

**HOLD.** Lower medians prevent a zero-regression claim. Three passes cannot separate small changes from noise.

All 21 pairs matched on prompt, output text and token IDs. All 18 greedy exactness digests matched. The sampled comparison covers the three seeded pairs only.

[Raw measurements](V091-YOGA-NEON-EXPF.json)
