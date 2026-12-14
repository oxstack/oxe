# Apple M2 Linux CPU inference for v0.7.0

Preview measurements on Linux aarch64, Apple M2, 16 GiB unified memory, four Avalanche and four Blizzard cores. The baseline is [eeae9b4](https://github.com/oxstack/oxe/commit/eeae9b4d64ab7ce3059845957b809abe3b1bf905). The final candidate is [0dd1c30](https://github.com/oxstack/oxe/commit/0dd1c30e6e02eac3a797b4b3dbc55d2a263e3c4d). Both are release-profile builds with the repository's Oryon flags, GCC 16 and Rust 1.99.1. No Snapdragon measurements were taken here.

## Runtime selection

Linux reports implementer `0x61` in `/proc/cpuinfo`. The scheduler caches the result and uses CPU capacity within the process affinity mask. On this M2 the 1024-capacity CPUs 4–7 run decode and speculative verification. The separate prompt team includes CPUs 0–3 (capacity 522) for segments of 64 tokens or more. Explicit `--oxe-cpus` selects a single team unless `--oxe-prefill-cpus` is also supplied. OXI uses the allowed CPU count by default on Apple. The server defaults to CPU attention on Apple because [forced Vulkan changed greedy summaries](APPLE-M2-OXE-VS-LLAMACPP.md).

### Packed kernels

Run `bash tools/lab/apple_mlx/cpu.sh` on the M2. Median of seven calls in rotating order on four performance cores, K=2048. M=1 rates are packed GB/s. Each variant matched production output byte for byte at M=1 and M=128 for all four formats. This is the 0-ULP check. `CTR_EL0` reported a minimum D-line of 64 bytes. The prefetch interval is a measured parameter, independent of cache-line assumptions.

| Format | Wave 14 | LDP | LDP + 64 B | LDP + 128 B | Production dispatch |
|---|---:|---:|---:|---:|---:|
| Q4_K | 63.261 | 47.640 | 48.682 | 48.295 | 61.946 |
| Q5_K | 45.329 | 45.144 | 45.381 | 45.284 | 45.153 |
| Q6_K | 46.306 | 45.323 | 51.936 | 46.283 | 52.300 |
| Q8_0 | 49.856 | 45.972 | 45.469 | 45.105 | 52.765 |

Only Q6_K switched (+12.2% in the paired leaf comparison). The existing Wave 14 single-lane K=2048 shape gate covers dense slices and head strips. Q5_K was within 0.2%, and Q4_K and Q8_0 lost throughput. The Q8_0 Wave 14 column is experimental. M=128 production reached 825.39, 650.33, 826.90 and 922.07 Gop/s respectively, faster than every trial wide leaf. The original 9,696 bytes of Wave 14 assembly text match the baseline object, including function offsets.

The [DiT trial](IDEOGRAM-46-ARM64-VULKAN-PROTOTYPE.md) reached 1.875 versus 1.819 TOPS for raw SMMLA at width 3072. At the model width 4608 the existing tile led 1.968 to 1.767 TOPS. Neither comparison includes the scaled GEMM. The existing int8-gemm tile stays enabled.

We repeated the raw comparison with the same packed bytes and dynamic 64 × 128 work units on both paths. The [integer suite](../../tools/lab/dit46/cpu.cpp) checked every int32 output against the trial tile at M=1024 and 4096, K=N=3072 and 4608. All comparisons passed. Median TOPS over three timed calls after warm-up at M=4096 follow.

| K=N | Existing 4P | Trial 4P | Existing 4P+4E | Trial 4P+4E |
|---|---:|---:|---:|---:|
| 3072 | 1.527 | 1.504 | 1.955 | 1.928 |
| 4608 | 1.292 | 1.271 | 1.994 | 1.901 |

The all-core team helped the existing tile at both widths. These rates exclude conversion, scaling, and the rest of the image pipeline. They do not measure end-to-end image generation.

## Greedy strict replay

Both builds served the [archived requests](APPLE-M2-OXE-VS-LLAMACPP.json) with the same models, templates, session keys and generation limits. MiniCPM5-15B-A2.5B Q4_K_M used DSpark. Nanbeige4.3-3B Q6_K used DFlash2 Q4_K_M. Each used automatic CPU placement, depth seven, 16,384 context, temperature zero and thinking disabled. Baseline forced CPU attention, candidate left the setting unset. Run one process at a time with `MemorySwapMax=0`. No OS cache flush. The edit repeat reused the entire prompt, and follow-ups include the actual preceding answer.

[Per-request timings and response digests](V070-APPLE-M2-FIRST-CLASS.json) cover SHA-256 of assistant content encoded as UTF-8. This checks greedy text only. It does not establish full-logit equality, generated ID equality or sampled-distribution parity.

The 14/14 responses matched between builds and against the archived plain CPU digests. Every request body also matched its archived SHA-256. All rates below are server tok/s, baseline → candidate, one pass per configuration. PP divides uncached prompt tokens by server prompt time. TG uses the reported predicted rate. Follow-ups list only newly evaluated input. A dash indicates full reuse.

### Final comparison

The final build keeps the original DSpark controller. Both sides used microbatch 1024 on MiniCPM5 and 4096 on Nanbeige. The installer uses 1024 on 16 GiB Apple systems. The Nanbeige run preserves the earlier lab setting.

| Model | Request | New input / output | PP | TG | Accepted / proposed |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | prefill2k | 2129 / 64 | 119.55 → 152.91 | 23.20 → 24.08 | 34/70 → 34/67 |
| MiniCPM5 | turn2_prefill2k | 30 / 64 | 45.87 → 47.26 | 20.25 → 21.01 | 30/85 → 31/87 |
| MiniCPM5 | prefill4k | 4061 / 64 | 97.42 → 126.83 | 21.40 → 19.88 | 32/61 → 34/70 |
| MiniCPM5 | turn2_prefill4k | 30 / 64 | 35.09 → 36.55 | 20.98 → 19.90 | 17/31 → 9/27 |
| MiniCPM5 | prose | 32 / 128 | 75.79 → 75.67 | 29.19 → 29.14 | 43/57 → 43/57 |
| MiniCPM5 | code | 44 / 160 | 90.02 → 79.55 | 29.13 → 28.59 | 74/133 → 73/164 |
| MiniCPM5 | edit_cold | 983 / 192 | 132.80 → 177.28 | 52.59 → 57.49 | 199/242 → 188/222 |
| MiniCPM5 | edit_warm | 0 / 192 | — | 82.81 → 82.81 | 186/186 → 186/186 |
| Nanbeige | prefill2k | 2414 / 64 | 49.95 → 65.70 | 10.64 → 10.51 | 45/113 → 45/116 |
| Nanbeige | turn2_prefill2k | 33 / 64 | 25.10 → 23.65 | 11.14 → 11.04 | 45/119 → 45/117 |
| Nanbeige | prose | 54 / 128 | 47.36 → 46.84 | 12.92 → 13.73 | 86/269 → 88/243 |
| Nanbeige | code | 65 / 160 | 41.70 → 40.33 | 11.60 → 11.74 | 104/381 → 103/358 |
| Nanbeige | edit_cold | 1066 / 192 | 55.83 → 72.35 | 22.95 → 22.98 | 174/252 → 174/246 |
| Nanbeige | edit_warm | 0 / 192 | — | 36.94 → 35.98 | 183/198 → 183/198 |

Summary prefill improved 27.9% at 2,129 tokens, 30.2% at 4,061 tokens and 31.5% at 2,414 tokens. Combined server prompt and generation times for those requests fell from 20.57 to 16.58 s, 44.67 to 35.24 s and 54.34 to 42.83 s. These sums exclude HTTP and queue overhead.

**Decode did not improve uniformly.** The 4K summary dropped 7.1% from 21.40 to 19.88 tok/s. MiniCPM5 cold edit gained 9.3% and warm edit held at 82.81 tok/s. Nanbeige summary decode dropped 1.2% and warm edit dropped 2.6%. Single passes cannot establish regression-free performance. The 65-token Nanbeige code input also ran slightly slower on the wider team.

Final peak process RSS was 10.54 GiB for MiniCPM5 and 5.82 GiB for Nanbeige. An additional MiniCPM5 replay during memory pressure reached 199,605 cumulative major faults by the 4K request and 13.33 tok/s decode. That run is included in the JSON under `final_mini_under_pressure`. After moving temporary build tools out of memory-backed storage and restarting the server, major faults held at 12,937 from the first response through the warm edit. Weight residency, clock speeds and background memory use were not fixed across runs.

## Why the DSpark controller stayed unchanged

The trial applied a 12-step cooldown when at most 40% of at least eight proposed lanes survived across four consecutive neural trees in strict MoE decode beyond position 3072. It left the target walk, copy path and sampled path intact. We dropped the trial because it failed to improve 4K consistently. The following tables retain the trial data. Their candidate column includes that experimental backoff.

### Full suite, microbatch 4096

| Model | Request | New input / output | PP | TG | Accepted / proposed |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | prefill2k | 2129 / 64 | 99.94 → 103.50 | 11.28 → 18.37 | 27/58 → 26/45 |
| MiniCPM5 | turn2_prefill2k | 30 / 64 | 41.26 → 47.36 | 16.68 → 16.79 | 23/82 → 23/78 |
| MiniCPM5 | prefill4k | 4061 / 64 | 90.96 → 107.61 | 9.92 → 5.36 | 28/64 → 9/61 |
| MiniCPM5 | turn2_prefill4k | 30 / 64 | 23.27 → 16.17 | 12.80 → 15.57 | 23/41 → 0/0 |
| MiniCPM5 | prose | 32 / 128 | 14.36 → 20.43 | 20.94 → 15.09 | 63/110 → 63/114 |
| MiniCPM5 | code | 44 / 160 | 70.81 → 19.37 | 22.68 → 20.24 | 88/177 → 83/140 |
| MiniCPM5 | edit_cold | 983 / 192 | 103.68 → 133.41 | 17.31 → 22.27 | 187/215 → 188/253 |
| MiniCPM5 | edit_warm | 0 / 192 | — | 70.19 → 62.69 | 186/186 → 186/186 |
| Nanbeige | prefill2k | 2414 / 64 | 49.95 → 64.36 | 10.64 → 10.58 | 45/113 → 45/116 |
| Nanbeige | turn2_prefill2k | 33 / 64 | 25.10 → 22.41 | 11.14 → 10.87 | 45/119 → 45/118 |
| Nanbeige | prose | 54 / 128 | 47.36 → 45.90 | 12.92 → 13.96 | 86/269 → 88/230 |
| Nanbeige | code | 65 / 160 | 41.70 → 41.44 | 11.60 → 11.77 | 104/381 → 104/351 |
| Nanbeige | edit_cold | 1066 / 192 | 55.83 → 66.61 | 22.95 → 21.75 | 174/252 → 173/262 |
| Nanbeige | edit_warm | 0 / 192 | — | 36.94 → 36.06 | 183/198 → 183/198 |

Nanbeige prefill rose 28.8% on the summary and 19.3% on the edit. MiniCPM5 prefill rose 3.6%, 18.3% and 28.7% on the 2K, 4K and edit inputs. Decode varied in both directions. MiniCPM5 experienced substantial paging on this desktop, despite zero swap in the server scope. The candidate cgroup accumulated over 526,000 major faults by the prose request. Toolchain installation overlapped part of the candidate MiniCPM5 run. Treat the 4096 results as a memory-pressure observation. The earlier lab's 95 proposals and 33 acceptances did not reproduce consistently. The guard also reacts to measured step time, so proposal counts can change even with identical output.

### MiniCPM5 repeat, microbatch 1024

With automatic grouping, aligned CPU passes can combine two microbatches. A 1024 microbatch bounds these passes to 2048 rows and reduces prefill scratch pressure. Both builds ran again in the same order with the same requests.

| Model | Request | New input / output | PP | TG | Accepted / proposed |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | prefill2k | 2129 / 64 | 119.55 → 151.20 | 23.20 → 22.78 | 34/70 → 34/67 |
| MiniCPM5 | turn2_prefill2k | 30 / 64 | 45.87 → 45.83 | 20.25 → 21.59 | 30/85 → 34/80 |
| MiniCPM5 | prefill4k | 4061 / 64 | 97.42 → 125.15 | 21.40 → 21.20 | 32/61 → 31/67 |
| MiniCPM5 | turn2_prefill4k | 30 / 64 | 35.09 → 35.14 | 20.98 → 20.39 | 17/31 → 19/38 |
| MiniCPM5 | prose | 32 / 128 | 75.79 → 69.80 | 29.19 → 27.04 | 43/57 → 47/105 |
| MiniCPM5 | code | 44 / 160 | 90.02 → 88.00 | 29.13 → 28.42 | 74/133 → 70/162 |
| MiniCPM5 | edit_cold | 983 / 192 | 132.80 → 176.73 | 52.59 → 51.39 | 199/242 → 199/253 |
| MiniCPM5 | edit_warm | 0 / 192 | — | 82.81 → 73.74 | 186/186 → 186/186 |

The trial reached 21.20 versus 21.40 tok/s at 4K and 73.74 versus 82.81 tok/s on the warm edit. The warm edit was below the trigger length, so its variation cannot be attributed to the cooldown alone.

## Reproduction

Use the GGUF files and SHA-256 values from the archived manifest under `$HOME/Data/models`. Build each revision with `cargo build --release --locked -p server` and preserve each binary separately. Run from the candidate checkout with the v0.5.18 tag available. Set BASE and AFTER to the corresponding binary paths.

```sh
replay() {
    systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no -p TimeoutStopSec=infinity \
        python3 tools/lab/apple_mlx/strict.py "$@"
}
replay "$BASE" --mini-only --ubatch-size 1024
replay "$BASE" --nano-only
replay "$AFTER" --mini-only --ubatch-size 1024 --default-attention
replay "$AFTER" --nano-only --default-attention
```

The [replay script](../../tools/lab/apple_mlx/strict.py) prints JSON lines and stops on a request or response hash mismatch. CPU timers exclude startup and weight packing. Memory figures come from Linux process status. Major faults are cumulative since launch.
