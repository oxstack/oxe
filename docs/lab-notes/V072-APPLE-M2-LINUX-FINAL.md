# Apple M2 Linux · v0.7.2 candidate

On 16 December 2026, strict CPU speculation matched plain greedy text on **30 of 30 responses** at [8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd). The pinned workspace still identifies itself as 0.7.1. The [receipts](V072-APPLE-M2-LINUX-FINAL.json) include request and response SHA-256, timings, memory readings, launch arguments and binary hashes.

**MiniCPM5 ran under substantial memory pressure.** Each completed DSpark process accumulated 3.94–5.42 million major faults. The file-backed weights exceeded available RAM on this active desktop. Treat these as results for this constrained session. They cannot establish a release regression against earlier M2 runs.

## Strict CPU medians

Three fresh servers per model, one request per case per server. MiniCPM5-15B-A2.5B Q4_K_M used DSpark. Nanbeige4.3-3B Q6_K used DFlash2 Q4_K_M. Each column has its own median. PP covers all newly evaluated prompt tokens, TG is server decode, both in tok/s. A dash means full prompt reuse. Draft counts are accepted / proposed. RSS is the process high-water mark through that request.

| Model | Case | New / cached / out | PP | TG | HTTP ms | Draft | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2129 / 0 / 64 | 21.97 | 2.77 | 119825 | 33 / 79 | 7.97 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 4.64 | 4.53 | 35149 | 63 / 116 | 7.97 |
| MiniCPM5 | Code | 44 / 0 / 160 | 6.00 | 5.41 | 36776 | 78 / 144 | 7.97 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 27.90 | 5.39 | 68973 | 178 / 212 | 8.01 |
| MiniCPM5 | Warm edit | 0 / 983 / 192 | — | 6.90 | 27815 | 186 / 186 | 8.01 |
| Nanbeige | Summary | 2414 / 0 / 64 | 52.58 | 8.57 | 53321 | 43 / 86 | 5.42 |
| Nanbeige | Prose | 54 / 0 / 128 | 38.61 | 12.52 | 12140 | 86 / 206 | 5.45 |
| Nanbeige | Code | 65 / 0 / 160 | 36.05 | 10.84 | 16575 | 103 / 340 | 5.46 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 61.39 | 19.29 | 27817 | 173 / 254 | 5.47 |
| Nanbeige | Warm edit | 0 / 1066 / 192 | — | 32.12 | 5980 | 183 / 198 | 5.48 |

## Protocol and checks

- Apple M2, 16 GiB unified memory, Omarchy Linux aarch64 7.3.0-11-1-ARCH. Locked release build with the server’s `flash` feature. Both models used `--engine oxe --ctx-size 16384`, default CPU placement (four performance cores for decode, all eight cores for prefill), default microbatch, draft depth seven, one sequence and idle reprefill disabled. No OS cache flush.
- [Wave 5 request hashes](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json) matched for all five cases. The [replay helper](../../tools/lab/macos/tiers.py) used the [manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and the pinned v0.5.18 source. All four GGUF hashes matched. Temperature zero, thinking and streaming disabled. Only the repeated edit requested cache reuse.
- Each pass used the same five request bodies as one fresh plain server per model with `--spec-type none`. We compared UTF-8 assistant content SHA-256, finish reason and lengths. This verifies greedy text parity. The HTTP responses cannot establish bitwise logit equality (0 ULP), token ID equality or sampled parity.
- Wall time covers loopback HTTP through JSON parsing, excluding startup and gaps between requests. PP is 1,000 × prompt_n / prompt_ms. TG uses predicted_per_second. Missing draft counters on plain runs are recorded as zero. VmHWM and major faults are cumulative per process. Every recorded process reported 0 B VmSwap and every scope peaked at 0 B swap under `systemd-run --user --scope -p MemorySwapMax=0`. Other applications used host swap. All completed oxe servers exited cleanly on SIGTERM and used 0% of one core over a three-second idle sample. The resident service was inactive.
- Order was Nanbeige plain and three strict passes, then MiniCPM5 plain and strict pass one. The host OOM daemon terminated the scope during the next summary. A subsequent pressure check stopped a retry by SIGTERM. Both partial attempts are excluded. Nanbeige comparisons ran between attempts. MiniCPM5 passes two and three and the MiniCPM5 comparison used individual scopes in a dedicated benchmark slice, with pressure recovery outside timed requests and a low-memory stop check.

## Fresh llama.cpp comparison

One CPU pass per model using the same request bodies and context. The local llama.cpp libraries report 1.1.1-dev, build 0, unknown commit. A server built from the accompanying source used four decode and eight batch threads, a single slot and zero GPU layers. MiniCPM5 used microbatch 256 with repacking disabled to limit memory use. Nanbeige used 4,096. These are single observations. The [archived M2 comparison](V070-APPLE-M2-VS-LLAMACPP.md) remains unchanged.

| Model | Case | New / cached / out | PP tok/s | TG tok/s | HTTP ms |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2129 / 0 / 64 | 27.71 | 7.21 | 85589 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 15.08 | 10.46 | 14269 |
| MiniCPM5 | Code | 44 / 0 / 160 | 17.00 | 12.29 | 15524 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 28.82 | 9.19 | 54897 |
| MiniCPM5 | Warm edit | 1 / 982 / 192 | 1.53 | 8.71 | 22589 |
| Nanbeige | Summary | 2414 / 0 / 64 | 29.60 | 3.40 | 100113 |
| Nanbeige | Prose | 54 / 0 / 128 | 30.29 | 6.67 | 20821 |
| Nanbeige | Code | 65 / 0 / 160 | 32.06 | 6.55 | 26301 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 32.71 | 5.05 | 70381 |
| Nanbeige | Warm edit | 1 / 1065 / 192 | 5.51 | 5.06 | 37933 |

## Vulkan probe

The Vulkan API reported Apple M2 (G14G B0), Vulkan 1.4.363, Mesa 26.3.0-devel (git-2ca4e495d9), Borealis, derived from Honeykrisp. `vulkaninfo` was unavailable. This commit [restricts Vulkan prefill to qwen4](../../crates/server/src/main.rs#L1011). The Nanbeige oxe launch with `--oxe-gpu-prefill vulkan` exited 2. No full-resident oxe result is available.

The separate llama.cpp Nanbeige probe exhausted the Vulkan compute buffer allocation at microbatch 4,096. With microbatch 128, 16,384 context and all layers requested on GPU, the prose request (54 in, 128 out) measured **63.46 PP and 9.48 TG tok/s**, 14244 ms HTTP. A second startup with verbose logging confirmed 45/45 layers offloaded and 2,816 MiB of Vulkan KV. This check is outside strict parity and CPU medians.
