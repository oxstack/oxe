# Yoga Slim 7x · 32 GiB live checks · 2026-12-18

Snapdragon X Elite, 12 cores, Linux aarch64, Hexagon v73. [Main c0589c9f](https://github.com/oxstack/oxe/commit/c0589c9f7b43e6c962d6f2fbfb23fb6b9ec7f1b2) versus [PR #314 ff47d7bc](https://github.com/oxstack/oxe/commit/ff47d7bc8b4e441a0e6827d170d5eef2c4ff2f34).

## #314 · HOLD

**30/30 text SHA-256 and complete ID sequences matched. 28/30 position/token/top-1 FP32 receipts matched.** Both misses were Nanbeige cold edits with 746 uncached tokens and 128 identical output IDs. Main itself varied. These runs cannot attribute the drift to the PR.

Pass | Main exactness prefix | Candidate exactness prefix
---|---|---
1 | `c7b8b2f336` | `834d30efca`
2 | `2a8ffb4157` | `2a8ffb4157`
3 | `c7b8b2f336` | `2a8ffb4157`

Pressure path **off** by startup evidence. Every candidate launch discovered and enabled DSpark or DFlash2, with no pressure skip. MiniCPM5 had at least 26.5 GiB available immediately before launch for an 8.5 GiB target plus 3 GiB headroom. Dense Nanbeige is excluded by architecture. The server emits no explicit off flag.

Three-pass medians in tok/s. Whole-prompt prefill and server decode timings. MiniCPM5 prose was slower in all three pairs. Other timings varied widely, including a 90.72–136.46 tok/s candidate warm edit range. Zero regression remains unverified.

Model | Workload | Main | PR | Change
---|---|---:|---:|---:
MiniCPM5 | 4K prefill | 257.70 | 262.16 | +1.73%
MiniCPM5 | 4K decode | 43.29 | 42.86 | −1.01%
MiniCPM5 | Prose | 57.84 | 55.08 | −4.79%
MiniCPM5 | Code | 62.42 | 63.15 | +1.16%
MiniCPM5 | Cold edit | 62.29 | 63.70 | +2.27%
MiniCPM5 | Warm edit | 134.35 | 134.03 | −0.24%
Nanbeige | 4K prefill | 115.04 | 117.49 | +2.13%
Nanbeige | 4K decode | 29.76 | 29.77 | +0.05%
Nanbeige | Prose | 17.92 | 19.92 | +11.17%
Nanbeige | Code | 19.94 | 20.37 | +2.19%
Nanbeige | Cold edit | 30.79 | 32.91 | +6.89%
Nanbeige | Warm edit | 54.26 | 57.44 | +5.85%

[Raw paired runs](V091-YOGA-PR314-REVERIFY.json) follow the [earlier protocol](https://github.com/oxstack/oxe/blob/b730116ff071e99d95d0d2e518b6aadbef0aa543/docs/lab-notes/V091-YOGA-PR314-32G-CHECK.md). All 60 prompt ID hashes matched the corresponding archived prompt. MiniCPM5-15B-A2.5B Q4_K_M then Nanbeige4.3-3B Q6_K, each AB/BA/AB. Fresh release servers with `flash,flash-npu-device`, default text backend, 8192 context, isolated state/prefix directories, reasoning and idle reprefill off. Nonstreaming greedy strict `/completion` with `exactness=true`, 32 tokens after 4096 and 128 elsewhere. Warm cache hits were 560/576 and 732/751. Two-second idle samples before and after each pass showed zero CPU ticks. Peak cgroup swap was 0 B.

## #297 · strict CPU coordinator passed on main

The ignored `live_independent_roots_match_isolated_logits` test passed on Qwen4-35B-A3B UD-Q4_K_S. A temporary sibling test repeated the isolated reference and 90 ticks at each width. **760/760 finite full-vocabulary FP32 rows matched** by SHA-256 of little-endian bits. Same 515-token prefix, 65×slot suffix in 64-token chunks, fixed token 10+slot, 2048 context, 8/8 threads. Local shards, temporary 18.06 GiB R4 sidecar.

B | Rows per slot | Aggregate tok/s | Gap p50 / p95 ms | Peak RSS GiB
---:|---|---:|---:|---:
2 | 90, 86 | 23.00 | 73.87 / 146.21 | 20.84
3 | 90, 86, 80 | 25.89 | 114.76 / 124.04 | 20.94
4 | 90, 86, 80, 72 | 24.76 | 153.69 / 209.26 | 21.01

[Raw hashes and timings](V091-YOGA-PR314-REVERIFY-QWEN4.json). Throughput is B divided by mean elapsed time between consecutive full-width tick completions. Each ready slot receives one result per tick. These coordinator gaps include verification between ticks and exclude suffix admission. HTTP streaming latency was outside this test. RSS is cumulative process VmHWM through each width, including isolated references. Peak cgroup swap was 0 B.

## #321 · live projection smoke passed, inspection discrepancy

All seven declarative image-flow tests and four image-npu declarative tests passed. A temporary copy of the latter replaced the emulator with a single v73 device session. Tile planning passed. Both split FP16 projections matched CPU exactly and W8A8 / W4A8 maximum absolute errors were 0.001221 / 0.000732 against a 0.025 limit. Both sides used `linear_group` including bias.

No Z-Image-Turbo or FLUX.1 Schnell/Dev weights located. The Z-Image download directory held metadata and locks. **Klein uses a separate pipeline**, so the following generation does not qualify those declarative checkpoints. CLI inspection recognized Klein 4B but reported `NeedsSetup` on the VAE's I64 `bn.num_batches_tracked`. The same manifest generated successfully.

FLUX.2 Klein Q8_0, fast, 512×512, four steps, seed 7, cold stages. HTTP through JSON took 26.732 s, peak RSS 7844.7 MiB, peak cgroup swap 0 B. DiT logged 28 W8A8 HMX and 52 CPU linears, 28 DSP calls on the last step. No total dispatch counter was reported. PNG SHA-256 `8ebe8615f0b4dbd75f0510e77ca1efb460e203271d306f74baa86353c69e9955`. [Inspection, tests and generation](V091-YOGA-PR314-REVERIFY-IMAGE.json).
