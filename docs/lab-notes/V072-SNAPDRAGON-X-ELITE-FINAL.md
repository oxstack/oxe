# oxe v0.7.2 candidate on Snapdragon X Elite

> **Resolved in [`de59cf23`](https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md).** The Hexagon v73 Q6_K synchronization fix passed 18/18 fresh speculative comparisons, 10/10 stress repeats and 10,240/10,240 hardware replays. Use the [post-fix JSON](https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.json) for Nanbeige. The original run below preserves the failure for diagnosis.

## Nanbeige after the fix

Independent medians from the three full DFlash2 passes. The plain control and extra stress pairs are excluded. Rates use newly evaluated prompt tokens and output tokens divided by their respective server times.

| Case | Prefill tok/s | Decode tok/s | HTTP ms |
|---|---:|---:|---:|
| prefill2k | 339.7 | 22.90 | 9826.4 |
| prefill6k | 240.7 | 12.07 | 31680.5 |
| prose | 117.7 | 30.53 | 4652.5 |
| code | 93.8 | 26.54 | 6723.3 |
| edit_cold | 339.9 | 39.40 | 8011.9 |
| edit_warm | — | 90.61 | 2120.5 |

## Original run before the fix

[Machine-readable receipts](V072-SNAPDRAGON-X-ELITE-FINAL.json) cover [8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) on Linux aarch64 with 12 Oryon cores, 32 GiB RAM and Hexagon v73 HMX.

**Strict parity failed on Nanbeige.** MiniCPM5 and Qwen4 each matched plain decoding on 18/18 requests. Nanbeige matched on 14/18. All 54 requests matched their plain counterpart on finish reason and full usage. The four failures differed in both content and complete message SHA-256. These are greedy response checks. They do not measure logit ULP distances.

Nanbeige pass 2 differed on the 6,319-token summary. Pass 3 differed on that summary and both 1,066-token edits. The two edits within pass 3 agreed with each other. A second fresh plain server repeated all six original plain responses exactly. That extra control is separate in the JSON and excluded from the medians. The cause remains unresolved. Treat the Nanbeige rates below as diagnostic only. All three passes are included.

The installed service was paused during measurements and restored afterward with HTTP 200 on `/health` and 0 B of service swap. Every benchmark ran inside a user systemd scope with `MemorySwapMax=0`. All sampled server and scope swap values were zero.

Across 72 primary requests, the median HTTP wall time minus server prompt and decode time was 1.33 ms. This includes client and server overhead on non-streaming loopback requests. Peak server VmHWM was 21.93 GiB. The restored v0.7.1 service recorded zero additional CPU time over a five-second idle sample.

## Strict single-request medians

Each metric is the median of three fresh speculative servers per model. Each server handled six sequential HTTP requests. The separate plain pass is excluded from medians. Input counts include cached tokens. Prefill covers the complete uncached prompt, including all microbatches. The warm edit reuses the entire prompt in RAM, so it has no prefill rate. Wall time includes the loopback HTTP request through reading and parsing the JSON response. VmHWM is the server process high-water mark through that row, including file-backed RSS. It excludes separate DSP allocations.

| Model | Task | In / out | Cached | Prefill tok/s | Decode tok/s | HTTP ms | Accepted / drafted | VmHWM GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | prefill2k | 2129 / 64 | 0 | 426.2 | 44.14 | 6447.2 | 28 / 52 | 10.67 |
| MiniCPM5 | prefill6k | 5452 / 64 | 0 | 562.3 | 44.96 | 11206.5 | 16 / 34 | 11.00 |
| MiniCPM5 | prose | 32 / 128 | 0 | 196.8 | 65.67 | 2109.0 | 43 / 57 | 11.00 |
| MiniCPM5 | code | 44 / 160 | 0 | 124.2 | 70.91 | 2729.3 | 94 / 167 | 11.03 |
| MiniCPM5 | edit_cold | 983 / 192 | 0 | 665.2 | 67.66 | 4316.8 | 143 / 280 | 11.03 |
| MiniCPM5 | edit_warm | 983 / 192 | 983 | — | 208.80 | 921.0 | 185 / 185 | 11.05 |
| Qwen4 | prefill2k | 2181 / 64 | 0 | 124.2 | 43.95 | 19011.7 | 44 / 79 | 21.47 |
| Qwen4 | prefill6k | 5548 / 64 | 0 | 302.9 | 42.87 | 19813.4 | 54 / 104 | 21.89 |
| Qwen4 | prose | 44 / 128 | 0 | 141.5 | 38.87 | 3597.7 | 78 / 233 | 21.89 |
| Qwen4 | code | 53 / 160 | 0 | 126.3 | 46.90 | 3829.4 | 112 / 258 | 21.89 |
| Qwen4 | edit_cold | 985 / 192 | 0 | 316.9 | 105.72 | 5568.1 | 179 / 208 | 21.89 |
| Qwen4 | edit_warm | 985 / 192 | 985 | — | 133.60 | 1441.4 | 204 / 204 | 21.89 |
| Nanbeige | prefill2k | 2414 / 64 | 0 | 313.6 | 19.51 | 11095.5 | 47 / 94 | 7.18 |
| Nanbeige | prefill6k | 6319 / 64 | 0 | 269.6 | 15.46 | 27607.6 | 39 / 128 | 7.42 |
| Nanbeige | prose | 54 / 128 | 0 | 46.9 | 29.68 | 5505.9 | 90 / 254 | 7.43 |
| Nanbeige | code | 65 / 160 | 0 | 97.4 | 24.73 | 7137.7 | 103 / 387 | 7.44 |
| Nanbeige | edit_cold | 1066 / 192 | 0 | 406.3 | 42.36 | 7256.2 | 174 / 241 | 7.44 |
| Nanbeige | edit_warm | 1066 / 192 | 1066 | — | 68.55 | 2802.3 | 183 / 198 | 7.46 |

## Reproduction

- Built both binaries with Cargo release and the lockfile from the pinned tree. The workspace version remains 0.7.1. Both executables reported 0.7.2 via `OX_BUILD_VERSION=0.7.2`. Used the local production ggml libraries and the public BSD-3 FastRPC headers at `cee3789f0dad7238908acf3c6fded7d17a71ba6a`. The server features were `flash,flash-npu-device`.
- Built a separate v73 skeleton with `npu/oxn/dsp/build-open-llvm.sh` and put its directory first in `DSP_LIBRARY_PATH`. The build audited 100 T0 symbols with zero HVX instructions. A live device echo and capability probe confirmed dense W4A8, W8A8, batch, SwiGLU and attention v2. The JSON records the selected NPU modes separately for each server. Device support for W4A8 does not imply that strict LLM prefill used it.
- Checked SHA-256 of all seven GGUF files against the [reference manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json). Paired MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16 and Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M. Qwen4 loaded the BF16 draft with its default internal Q4_K quantization.
- Used `target/release/oxe-server --alias lab --oxe-npu-prefill auto --ubatch-size 2048 --ctx-size 16384` with the corresponding model. Iteration 0 used `--spec-type none` without a draft. Iterations 1–3 used the companion draft with `--spec-draft-n-max 7` and `draft-dspark` or `draft-dflash2`. Set `OXN_ATTENDED=1`, `OXE_NPU_STRICT=1` and `OXE_BATCH_MAX_SEQS=1`. Qwen4 also used `--engine qwen4` and `OXE_PREWARM=1`. The first request started on health readiness and overlapped background prewarming. The 2k and 6k rows therefore measure different startup conditions.
- Used [Wave 5 request construction](../../tools/lab/macos/tiers.py) and verified all rendered prompts against the [X Elite prompt hashes](V070-X-ELITE-SHOWCASE.json). The input is the v0.5.18 workspace_sam.rs source. Used temperature zero, thinking disabled, streaming off, one session per task and caching only on the repeated edit. The JSON includes request hashes, SHA-256 of UTF-8 response content, a separate hash of the complete assistant message serialized as sorted compact UTF-8 JSON, finish reason and full usage. Absent draft counters are recorded as zero.

## Ideogram 4.6

Each fresh process ran one 512×512 job with seed 7 and “A letterpress card reading OXE”. The timer covers `image_flow::images::Job::run` through return, excluding PNG export. The runner linked the same release build’s image-flow library with device support. A private manifest selected W4A8 and `OXE_IDEOGRAM_SWIGLU=1`. An excluded fast warmup populated 422 packed cache files. Both measured runs retained 422 files, skipped zero steps and used zero swap. Both PNGs decoded at the requested dimensions, had distinct SHA-256 digests and clearly read “OXE” on visual inspection.

| Mode | Default steps | Warm job seconds |
|---|---:|---:|
| Fast | 8 | 69.28 |
| Turbo | 6 | 48.56 |
