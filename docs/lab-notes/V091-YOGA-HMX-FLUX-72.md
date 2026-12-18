# Yoga FLUX.2 Klein HMX placement experiment

[Raw HTTP and oxi measurements](V091-YOGA-HMX-FLUX-72.json) · [baseline c0589c9f](https://github.com/oxstack/oxe/commit/c0589c9f7b43e6c962d6f2fbfb23fb6b9ec7f1b2)

[Candidate b382c923](https://github.com/oxstack/oxe/commit/b382c9238d6e224218eea074365de629eba59e64) placed 72 of 80 DiT linears on HMX, up from 28. Median first-request wall time fell 16.2% and median repeat time fell 13.2% across three pairs. The sample is small and cold times varied.

## HTTP wall time

Yoga runs Linux on a 12-core Snapdragon X Elite with 32 GiB RAM and Hexagon v73. Both builds used Rust 1.100.1, Oryon-1, release optimization, 16 codegen units, LTO off and debug info off. These are local experimental builds. The manifest enabled NPU encoding and DiT with the Klein 4B and Qwen3-4B Q8_0 GGUFs and FLUX.2 VAE.

Each build in a pair used a fresh loopback server and two POSTs to `/v1/images/generations` with `klein:fast`, “A letterpress card reading OXE”, 512×512, four steps and seed 7. Cold means first request after server readiness. The filesystem cache remained intact. Timing includes the full JSON response. Warm repeats reused conditioning and VAE and repacked DiT. All runs used `OXI_NPU_STATS=1`.

| Pair and order | Main cold (s) | Main warm (s) | Candidate cold (s) | Candidate warm (s) |
|---|---:|---:|---:|---:|
| A · main first | 30.749 | 23.215 | 23.938 | 20.655 |
| B · candidate first | 28.100 | 22.920 | 23.557 | 19.780 |
| C · main first | 25.693 | 24.127 | 23.451 | 20.153 |
| Median | 28.100 | 23.215 | 23.557 | 20.153 |

The initial baseline check before the CPU strict run took 23.588 s cold and 23.463 s warm. It had no paired candidate and is excluded from the medians. The 2048 MiB control changed only the budget cap and ran once after pair A. It placed 54 HMX and 26 CPU linears and took 24.231 s cold and 21.521 s warm.

## Where the time went

Separate `oxi generate` profiles used the same prompt, seed, size and steps, cached `cond-native` CPU GGML conditioning, 12 threads, `--noise sdcpp --vae-conv int8 --backend fast --npu device`, a single session, K chunks up to 3072 and `OXN_W8A8=3pass` to match HTTP DiT arithmetic. The CLI defaults to W8 otherwise. Each cell below lists seconds for steps 1 through 4. Counters overlap.

| MiB | HMX / CPU | Pack s | Total per step | Attention | Linears | Quantization |
|---:|---:|---:|---|---|---|---|
| 768 | 28 / 52 | 0.609 | 5.872, 5.412, 4.952, 4.747 | 0.724, 0.939, 0.740, 0.665 | 4.614, 4.217, 3.891, 3.711 | 0.112, 0.138, 0.233, 0.276 |
| 2048 | 54 / 26 | 1.723 | 4.628, 4.100, 4.320, 3.905 | 0.707, 0.484, 0.862, 0.472 | 3.288, 3.297, 3.188, 3.100 | 0.184, 0.232, 0.182, 0.238 |
| 3090 | 72 / 8 | 2.503 | 4.561, 3.833, 3.608, 3.647 | 0.397, 0.467, 0.403, 0.452 | 2.728, 2.995, 2.773, 2.952 | 0.275, 0.290, 0.344, 0.159 |

Packing cost rose by 1.894 s. At 3090 MiB the DSP took about 0.964 s per step and unpacking took 1.284–1.552 s per step. The projected 12–16 s HTTP range was out of reach in these runs.

## Image and device checks

`oxi compare` calls `image_vae::psnr` on decoded RGB. Candidate versus baseline measured 28.081 dB. Against CPU strict the baseline measured 21.141 dB, 2048 MiB measured 21.848 dB and 3090 MiB measured 22.092 dB. The OXE lettering stayed legible on the same card with small shifts in edges, texture and shadow. This single prompt cannot establish general visual quality. All three W8A8 profiles reported zero non-finite delivered values.

All six candidate HTTP PNGs were byte-identical with SHA-256 `5bee8b03cb4dd93dd07240219a7c94647cbde10606909ace92eaf5ec72f10068`.

The 3090 MiB payload occupied 26 × 128 MiB weight slabs. Two 64 MiB inputs, one 128 MiB output and a 16 KiB batch buffer brought the peak to 30 DiT slots, versus 10 at 768 MiB and 21 at 2048 MiB. Counts combine oxi weight capacity with sampled DMA mappings, excluding three 4 KiB FastRPC housekeeping mappings. No slot-limit errors occurred. Each benchmark ran under a separate systemd user unit with `MemorySwapMax=0` and 0 B peak cgroup swap. Cgroup memory peaks alone omit some DMA and shared file costs.

After the image process exited, a fresh MiniCPM5-15B Q4_K_M server returned “hello” for a short chat. With a 441-token prompt, the first 40 generated tokens were reasoning only. Retrying with a 256-token allowance returned “hello” after 114 NPU prefill calls, no reported device error and a logged release of 3,573,563,392 DMA bytes. This separate MoE session used 32 slots including the command buffer. The 31-slot ceiling applies to the image path. Reopening and releasing the device checks for an immediate session leak. Longer-term leak behavior was outside this test.
