# Apple M2 Linux · v0.8.0 candidate benchmark

On 16 December 2026, the strict CPU server at [ff74bc3](https://github.com/oxstack/oxe/commit/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087) matched plain greedy response text on **24/24 default comparisons** and **24/24 comparisons with H14 enabled and loaded**. Every benchmark scope recorded **0 B peak swap**. The desktop already used zram.

The pinned workspace and CLI report **0.7.2**. This is a candidate measurement. The locked `flash` server runs strict Linux text inference on the CPU. Mesa Aurora 26.3.0-devel (2ca4e495d9e) was installed. [The Linux Vulkan path](../ENVIRONMENT.md) requires the separate `resident` feature and `OXE_SPIRV_RESIDENT=1`, and accepts only eligible cold turbo prompts of 128–2,560 tokens. These results cannot establish Honeykrisp performance or 0-ULP logit equality.

## Strict decode

Each cell gives **median / arithmetic mean** in tok/s over three serial passes in one server per row. The [JSON measurements](V080-BENCH-M2-LINUX.json) include the single-pass plain controls, hashes, request timings, memory counters and build identity.

| Configuration | Prose | Code | Cold edit | Warm edit | Prose T=0.6 | Greedy matches |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 default | 4.47 / 5.36 | 7.74 / 7.80 | 4.53 / 5.34 | 17.52 / 15.17 | 5.53 / 4.96 | 12/12 |
| MiniCPM5 H14 | 3.89 / 5.57 | 6.51 / 6.59 | 4.90 / 4.99 | 12.21 / 12.57 | 3.97 / 4.27 | 12/12 |
| Nanbeige default | 16.28 / 15.89 | 13.00 / 12.81 | 10.07 / 9.66 | 27.29 / 27.24 | 19.07 / 16.53 | 12/12 |
| Nanbeige ANE flag, CPU fallback | 15.77 / 15.70 | 14.14 / 13.21 | 10.41 / 9.85 | 27.25 / 27.03 | 19.37 / 18.75 | 12/12 |
| Nanbeige file CPU | 12.33 / 13.49 | 14.34 / 14.13 | 10.21 / 9.89 | 27.26 / 26.18 | 15.26 / 17.79 | 12/12 |
| Nanbeige file H14 | 12.89 / 12.73 | 11.51 / 11.34 | 8.16 / 7.99 | 27.28 / 24.62 | 14.38 / 15.70 | 12/12 |

MiniCPM5-15B-A2.5B Q4_K_M used FP16 KV and DSpark Q8_0. Nanbeige4.3-3B Q6_K used KV8 and DFlash2 Q4_K_M. Both servers discovered their five-layer companion automatically with depth seven and SAM enabled. Plain controls used `--spec-type none`.

The opt-in setting was `OXE_M2_ANE_DRAFT=1`. Nanbeige first reported a CPU fallback for insufficient memory. The file rows repeat the comparison with `--oxe-weights file` on plain, CPU draft and H14 draft. Compare H14 against file CPU for Nanbeige. MiniCPM5 needed no override. The driver recorded 25,380 jobs during Nanbeige H14 and 10,935 during MiniCPM5 H14. Both loaded five QKV and SwiGLU layers without reported execution fallback. Every warm edit in these two runs added zero driver jobs. The warm results measure reuse with H14 enabled.

## Whole-prompt prefill

One strict request per size with default drafting, zero cached tokens and two output tokens. The 4K requests followed the decode passes. The 16K request used a fresh server with 16,640 context. Input was a synthetic array of consecutive token IDs starting at 1,024 sent to `/completion`. Rates use the full server prompt timer.

| Model | Input tokens | Seconds | tok/s |
|---|---:|---:|---:|
| MiniCPM5 | 4,096 | 63.581 | 64.42 |
| MiniCPM5 | 16,384 | 460.305 | 35.59 |
| Nanbeige | 4,096 | 92.122 | 44.46 |

## Memory and host load

Apple M2, eight CPU cores, 16 GiB unified RAM, Omarchy Linux aarch64 7.3.0-11-1-ARCH. Each server and its local client ran in a separate `MemorySwapMax=0` scope. Peak RSS uses the largest server VmHWM observed after requests and the five-second idle interval. Scope swap uses memory.swap.peak. All process VmSwap samples and scope OOM counters were zero. Idle CPU uses process ticks as a percentage of one core over five seconds.

| Configuration | Peak RSS GiB | Major faults | Scope swap B | Idle CPU % |
|---|---:|---:|---:|---:|
| Nanbeige plain | 3.88 | 7 | 0 | 0.00 |
| Nanbeige default | 5.61 | 105 | 0 | 0.00 |
| Nanbeige ANE flag, CPU fallback | 5.23 | 2,432 | 0 | 0.00 |
| Nanbeige file plain | 3.28 | 3,254 | 0 | 0.00 |
| Nanbeige file CPU | 4.64 | 28 | 0 | 0.00 |
| Nanbeige file H14 | 6.05 | 527 | 0 | 0.00 |
| MiniCPM5 plain | 7.86 | 496,148 | 0 | 0.00 |
| MiniCPM5 default | 8.24 | 4,445,270 | 0 | 0.00 |
| MiniCPM5 H14 | 8.90 | 4,147,287 | 0 | 0.00 |
| MiniCPM5 16K | 8.02 | 2,423,233 | 0 | 0.00 |

MiniCPM5 incurred millions of major faults under memory pressure. File-backed weights could be evicted and read again despite zero process swap. RSS excludes evicted weights and may omit device allocations. No OS cache flush, clock control or thermal normalization. These short runs describe this desktop session.

## Protocol and limits

- Built both binaries with Rust 1.99.1 using `cargo build --release --locked --features flash --bin oxe --bin oxe-server -j4`. No engine changes. CPU placement was automatic, four decode threads and eight prefill threads. The single-client harness used `OXE_BATCH_MAX_SEQS=1`, `--no-idle-reprefill`, 4,608 context for chat and the default microbatch. An excluded pilot with automatic batching reprocessed the edit prompt.
- Used the [prompt manifest](APPLE-M2-OXE-VS-LLAMACPP.json) with its pinned source and edit slice. Each pass sent prose, code, cold edit, identical warm edit and sampled prose to the loopback chat endpoint. One user message, thinking disabled, nonstreaming, 64-token cap. Only the immediate warm repeat requested cache reuse. MiniCPM5 evaluated 32, 44 and 983 tokens for prose, code and edit. Nanbeige evaluated 54, 65 and 1,066. Warm edits reused the entire prompt.
- Decode uses the server's predicted tokens per second. JSON wall times include local HTTP. Greedy checks compare SHA-256 of UTF-8 assistant content against one plain response per identical request and weight setting. Sampled prose uses seeds 701–703 at T=0.6 and contributes throughput only. Text hashes cannot verify full-vocabulary logit bits or the sampled distribution.
