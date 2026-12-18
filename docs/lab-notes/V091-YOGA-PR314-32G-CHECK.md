# Yoga Slim 7x · PR #314 on Snapdragon X Elite

Three paired passes on Linux aarch64, 32 GiB installed. Main `22d9b79cdce25fc3bfa121267ab152344378fa92` and candidate `604a3dff5c7133febb5dbf88b5a3ae2d658d9d69` ran in AB, BA, AB order. Each pass used a fresh release server with flash-npu-device, isolated state and prefix directories, strict mode, reasoning off and idle reprefill disabled. Each idle check sampled process ticks for two seconds. All servers measured 0.00% idle CPU before and after requests and 0 B peak cgroup swap.

MiniCPM5-15B-A2.5B Q4_K_M and Nanbeige4.3-3B Q6_K used 8,192 context. The PR head was tested as submitted, including its earlier base.

Rates are medians in tok/s. Prefill covers the whole prompt. Decode uses up to 128 tokens, or 32 after long prompts. Warm edit appends a comment to the same test file. Positive change means faster.

Model | Metric | Main | PR | Change
---|---|---:|---:|---:
MiniCPM5 | 4K prefill | 262.9372 | 263.3345 | +0.151%
MiniCPM5 | 4K decode | 44.1093 | 43.6655 | -1.006%
MiniCPM5 | Prose decode | 46.2733 | 54.4845 | +17.745%
MiniCPM5 | Code decode | 66.9245 | 66.4766 | -0.669%
MiniCPM5 | Cold decode | 56.8851 | 52.1681 | -8.292%
MiniCPM5 | Warm decode | 136.2667 | 134.2697 | -1.466%
Nanbeige | 4K prefill | 117.4227 | 115.7242 | -1.446%
Nanbeige | 4K decode | 27.2296 | 30.6332 | +12.500%
Nanbeige | Prose decode | 18.5594 | 19.7255 | +6.283%
Nanbeige | Code decode | 22.6739 | 19.8595 | -12.412%
Nanbeige | Cold decode | 33.5413 | 35.0157 | +4.396%
Nanbeige | Warm decode | 54.7318 | 58.2810 | +6.485%

**HOLD.** Lower medians prevent a zero-regression claim. Three passes cannot separate small changes from noise.

All 30 paired non-streaming greedy requests matched on text and complete token IDs. The position/token/top-1 FP32 hash matched in 28 of 30 pairs. Nanbeige cold edit produced `2a8ffb4157…` on all main passes and the first PR pass. PR passes two and three returned `c7b8b2f336…`. Each evaluated 746 uncached input tokens and generated the same 128 IDs. This warrants investigation before claiming numerical parity. The data do not isolate the cause.

All warm edits reused 560 of 576 MiniCPM5 tokens or 732 of 751 Nanbeige tokens. Both builds auto-discovered DSpark for MiniCPM5 and DFlash2 for Nanbeige. The PR predates streamed token IDs, so both builds used the same non-streaming API.

[Raw measurements](V091-YOGA-PR314-32G-CHECK.json)
