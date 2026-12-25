# Frontier 2 on Apple M4 Pro

Apple M4 Pro, 20 GPU cores, 48 GiB unified memory, macOS arm64. Base `3216b535`. These measurements qualify this branch only. MiniCPM5 continues to use CPU/SME2 decode by default. No release benchmark or speed recommendation changes.

## Decision

All 63 same-backend strict checks passed. The two MiniCPM5 plain backends returned different hashes in all 15 cross-backend comparisons. Switching during an edit would change the reference sequence. Keep the backend fixed for the session. Strict Metal warm edit reached 231.83 tok/s, but plain decode stayed below 83 tok/s and strict prose and code stayed below 74 tok/s. The default promotion gate failed. No CPU guard, relaxed acceptance rule or KV reuse boundary changed.

## Synthetic Klein 1024²

Four seeded steps followed by VAE decode. A is the original binary. B uses 64×64 double-buffered panels, a 16-column group, stride 32, padded attention panels, separate scratch ranges for text and image, and a 64×64 Winograd product for aligned shapes. Other VAE shapes keep their original 32×32 tile.

| Arm | Total s | DiT s | VAE s | Growth B |
|---|---:|---:|---:|---:|
| A | 29.167824 | 27.714147 | 1.451189 | 0 |
| B | 28.719911 | 27.258497 | 1.458824 | 0 |
| B | 28.896830 | 27.467737 | 1.426719 | 0 |
| A | 29.141185 | 27.515144 | 1.623269 | 0 |

The median fell from 29.1545 to 28.8084 s (1.19%). Both B runs beat both A runs. The 26.5 s gate failed. The last A run had a slower VAE, so the overall difference is weak evidence for the size of the gain. Two runs per arm do not establish a new performance floor.

| Group columns | Stride 32, s | Stride 40, s |
|---:|---:|---:|
| 4 | 29.387 | 30.286 |
| 8 | 28.890 | 30.112 |
| 16 | 28.716 | 29.819 |

All six screening runs and all four ABBA runs had zero measured allocation growth. SHA-256 over finite little-endian FP32 values matched both required digests on every run.

- Latent `12b8cee19d16b36af5499b04a90bf80d17397116f343b5a72a7bacdf037445df`
- RGB `7f1ba0a8ebb42e3dc3e5acc876d8f8aa27f50cb137e4ebb676c69b7046ff08db`

## First draft on a fresh HTTP server

The first strict prose completion follows the archived prompt preparation and a six-second idle interval. Only these diagnostic runs use `OXE_METAL_RESIDENT_PROFILE=wall`. Times are milliseconds relative to command commit at zero. Wall includes encoding, waiting and output copies. Overhead is wall minus GPU duration. The baseline includes the timestamp instrumentation.

| Run | Encode start | Kernel start | Kernel end | GPU start | GPU end | GPU | Wall | Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | -0.2203 | 0.0287 | 105.7485 | 106.1515 | 116.8504 | 10.6989 | 117.3252 | 106.6263 |
| 1 | -0.1389 | 0.0115 | 0.6263 | 0.6577 | 13.4561 | 12.7984 | 13.6863 | 0.8879 |
| 2 | -0.1580 | 0.0222 | 0.5950 | 0.6253 | 13.6530 | 13.0277 | 13.9866 | 0.9589 |
| 3 | -0.1456 | 0.0276 | 2.0472 | 2.0778 | 13.6341 | 11.5563 | 13.8775 | 2.3212 |

The baseline spent 105.72 ms between kernel start and end. Gathering the selected 1,152-byte embedding rows into scratch avoids referencing the full target mapping in draft commands. A trial with that change before startup preparation measured 2.8945 ms of overhead. Request activity now enqueues a short projection referencing the packed draft weights. A weak reference lets the hint expire when the draft lease ends.

Median overhead was 0.9589 ms. One of three requests exceeded 2 ms. Median wall was 13.8775 ms, above the 3.5 ms goal. The first real GPU execution took 11.56–13.03 ms. Startup separately copied 222,467,072 bytes of weights and scales in 11.35–15.43 ms and ran an empty-prefix draft in 16.09–17.02 ms. The new packed buffer duplicates source storage. No pending features are injected during warmup.

In the three diagnostic processes, device allocation rose from 9,594,339,328 B at the first real draft to 9,855,664,128 B at the second and stayed there for the remaining drafts. That 261,324,800 B increase spans the first target verification. The HTTP harness does not sample whole-device allocations for every model. A universal zero-growth claim is unsupported.

## MiniCPM5 decode experiments

The target and CPU share the packed Q4_K layout. A trial read each 96-byte header as six aligned vectors without changing that layout. With 128-thread direct dispatches, fused next-layer normalization, 16-head attention groups, concurrent shared projection and staged draft panels, single-row routed bandwidth fell to 120.7 GB/s (Q6_K) and 99.5 GB/s (Q4_K). Plain HTTP prose, code, edit and warm edit with the grouped attention and merge path after removing the header and concurrency experiments reached 74.65, 79.95, 74.91 and 74.47 tok/s against 76.93, 83.38, 81.10 and 79.48 for the control. A separate normalization pass before QKV also trailed the control across the four cells. These experiments were removed. A new persistent target weight layout, across-row flash kernel, precomputed draft rotation and SME2 repack were not qualified.

The final routed replay checks passed for widths 1 through 16 at layers 1 and 12. Effective throughput counts logical packed expert bytes. All timed widths missed the 185 GB/s minimum.

| Down | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Layer 1 Q6_K | 149.1 | 166.4 | 182.1 | 183.4 | 169.4 |
| Layer 12 Q4_K | 135.9 | 151.9 | 159.7 | 154.0 | 125.6 |

The release allocation probe reported 0 B growth on repeated verification and multi-slot decode at widths 1–8 and 16, and on relaxed verification at widths 6–9 and 16. Strict verification at width 8 took 38.717 ms. Repeating the empty-prefix preparation reused the allocation and left the proposal count at zero.

The MiniCPM5 example checked bitwise logits, taps and KV at widths 1–16, multi-span and tree replay, restore, partial commit and resident continuation. Speculative tokens were checked against plain decoding on the same backend. CPU and Metal greedy sequences can differ. In the warm example the first difference was at index 29. These checks do not establish cross-backend numerical accuracy.

The separate adaptive CPU pause experiment at `c9a381c6` reported strict prose, code, cold edit and warm edit moving from 81.22, 82.95, 105.99 and 227.91 to 102.50, 102.76, 132.68 and 228.69 tok/s in its A/B run. Its repeated qualification was noisier. This branch excludes that parallel change.

## Archived HTTP qualification

The final release server uses `server/flash`, LTO off, eight codegen units and incremental compilation off. The runs used `tools/lab/round10_http.py` with local log filtering, the archived source fixture verified by SHA-256, fresh processes per arm, cloned warm weight caches, `OXE_FORBID_FALLBACK=1`, `OXE_METAL=on`, one sequence, greedy sampling and exactness receipts disabled. The plain arm ran three times. The other three arms rotated order each pass. Each hash covers the comma-separated returned token IDs. A strict mismatch counts a different SHA-256 from the corresponding plain pass on that backend.

Each cell is the median of three in tok/s. 4K and 16K measure prefill with 4,096 and 16,384 input tokens and 64 requested output tokens. Prose, code and edit measure decode with limits of 128, 160 and 192 tokens. Warm edit repeats the edit after priming the prompt cache with one output token. Other timed prompts disable prompt reuse.

MiniCPM5-15B-A2.5B Q4_K_M uses F16 KV, context 8,192 and DSpark with up to seven drafts. Metal explicitly enables decode, verification and DSpark. Nanbeige4.3-3B Q6_K uses context 8,192 and DFlash2 Q4_K_M. Qwen4-35B-A3B UD-Q4_K_S uses context 21,504 and MTP with three drafts. Only Qwen4 runs 16K. Plain disables speculation.

| MiniCPM5 CPU | 4K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| plain | 998.32 | 73.05 | 91.31 | 99.08 | 104.20 |
| strict | 981.44 | 91.10 | 73.27 | 83.55 | 208.84 |
| fast | 982.79 | 87.57 | 56.80 | 109.44 | 174.86 |
| turbo | 980.09 | 94.53 | 69.31 | 134.12 | 170.00 |

Strict mismatches 0/15. Unstable plain workloads 0.

| MiniCPM5 Metal | 4K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| plain | 1005.64 | 82.72 | 82.01 | 79.74 | 79.39 |
| strict | 962.56 | 73.05 | 73.72 | 136.80 | 231.83 |
| fast | 977.82 | 73.13 | 73.24 | 134.26 | 231.84 |
| turbo | 979.32 | 72.85 | 72.64 | 131.08 | 231.94 |

Strict mismatches 0/15. Unstable plain workloads 0.

| Nanbeige | 4K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| plain | 372.91 | 30.27 | 25.72 | 27.66 | 26.12 |
| strict | 348.72 | 37.31 | 35.38 | 53.31 | 59.23 |
| fast | 332.68 | 39.04 | 37.99 | 49.39 | 77.61 |
| turbo | 341.81 | 38.88 | 34.43 | 40.39 | 73.57 |

Strict mismatches 0/15. Unstable plain workloads 0.

| Qwen4 | 4K | 16K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|---:|
| plain | 725.83 | 734.26 | 51.94 | 51.80 | 51.86 | 52.19 |
| strict | 707.18 | 716.47 | 75.06 | 81.14 | 139.68 | 164.96 |
| fast | 707.11 | 724.68 | 77.52 | 79.74 | 129.64 | 165.34 |
| turbo | 708.27 | 727.27 | 75.46 | 89.54 | 139.79 | 165.24 |

Strict mismatches 0/18. Unstable plain workloads 0.

[Raw measurements, relative timings and hashes](V011-FRONTIER2-APPLE-M4-PRO-FINAL.json)
