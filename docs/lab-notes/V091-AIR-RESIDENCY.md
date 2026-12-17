# MiniCPM5 under memory pressure on Linux M2

On a 16 GiB M2 MacBook Air running Linux aarch64, the preview beat llama.cpp v1.2.0 on all five **median** rates for each model. **The first MiniCPM5 pass missed prose, code and cold edit.** Three short runs cannot establish steady performance across cache or thermal states. There is no live 32 GiB comparison here.

[Raw requests, timings, token IDs, memory counters and hashes](V091-AIR-RESIDENCY.json) identify the measured revisions. Both engines used the same GGUF per model, 16,384 context, CPU only, four decode workers on cores 4–7 and eight prefill workers on cores 0–7. The table shows tokens per second. Anonymous RSS is a 50 ms sample peak in MiB. Total RSS is VmHWM in GiB. Both memory columns show medians.

| Model and build | Prefill | Prose | Code | Cold edit | Warm edit | Anon MiB | Total GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M preview | 39.48 | 15.46 | 20.09 | 12.77 | 39.31 | 302.2 | 7.983 |
| MiniCPM5 llama.cpp | 20.08 | 9.32 | 9.48 | 7.04 | 16.91 | 563.1 | 7.597 |
| Nanbeige4.3-3B Q6_K preview | 56.86 | 7.98 | 18.38 | 8.01 | 37.73 | 4647.3 | 5.041 |
| Nanbeige llama.cpp | 27.96 | 6.12 | 7.29 | 6.70 | 6.68 | 5951.9 | 7.435 |

## First pass and cache effects

The MiniCPM5 preview used a packed file on Btrfs. llama.cpp read the original GGUF on exFAT with repacking disabled. The preview reduced anonymous memory while keeping more file pages resident. Peak total RSS increased by 0.386 GiB versus llama.cpp. The preview had 82,232 median major faults against 437,087, but the fewest faults came on the slowest pass. Process reads include startup.

| MiniCPM5 preview | Prefill | Prose | Code | Cold edit | Warm edit | Read GiB | Major faults |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.99 | 8.99 | 7.62 | 5.23 | 36.80 | 19.82 | 58,767 |
| 2 | 42.48 | 16.85 | 20.09 | 15.16 | 39.36 | 7.13 | 82,232 |
| 3 | 39.48 | 15.46 | 20.73 | 12.77 | 39.31 | 6.01 | 176,013 |

Every pass started a fresh server. We did not flush caches or normalize temperature. The two models ran in groups, MiniCPM5 first. The llama.cpp runs preceded the final preview build, with intermediate experiments between them. The first preview run followed compilation and removal of the build directory. Cold edit means no prompt reuse. It does not imply cold file pages.

## How to reproduce

Build oxe-server with `cargo build --release --locked --bin oxe-server -j4`. Launch with only the model and port and keep the original companion beside each model. Use Linux systemd scopes with MemorySwapMax=0. Build llama.cpp tag v1.2.0 with native CPU support, static linking, Release mode, UI and OpenSSL off. Run llama-server with `-c 16384 -np 1 -t 4 -tb 8 -C f0 -Cb ff --cpu-strict 1 -ngl 0 --no-webui`, adding `--no-repack` only for MiniCPM5.

Replay the five JSON inputs serially on /completion. Use the server prompt timer for 128 uncached IDs followed by two generated tokens. Use the prediction timer for 32 generated tokens each on prose, code and both edits. Only the immediate repeat asks for reuse. oxe reused 122 and 123 tokens respectively. llama.cpp reevaluated the last prompt token. Different outputs across engines can change expert traffic.

All six preview passes matched the saved v0.9.0 plain greedy IDs, covering 780 tokens with temperature zero and EOS ignored. All reported strict mode. Both engines measured zero swap and no CPU ticks over five seconds after two seconds of rest. This checks the listed prompts and cache schedule only.

## Memory accounting

A separate 59f0b6c8 automatic run used DSpark at depth seven with 32 verify lanes. Its 996.48 MiB warm anonymous snapshot comprised 286.98 MiB of heap, 141.30 MiB in a large unnamed mapping, 567.59 MiB in smaller unnamed mappings and 0.61 MiB in named mappings. The 8,892 MiB packed target mapping contributed zero anonymous pages. The plain control reached 277.42 MiB. At readiness the difference was already 669.24 MiB. DSpark logged 494.6 MiB of repacked weights and 80.0 MiB of eagerly initialized KV. The remaining roughly 94.6 MiB at readiness includes other allocations and allocator retention that smaps cannot separate. Another 49.82 MiB of net difference accrued during requests. The earlier 1,006.2 MiB Wave 1D median has no equivalent allocation trace.

The preview skips automatic DSpark when the joint budget exceeds available memory. It retains a 16-lane SAM verifier for copies, takes one step on a miss and keeps the same 448 MiB FP16 target KV capacity. Reported decode scratch drops from about 0.09 GiB to 0.05 GiB. These capacities do not correspond directly to resident bytes.

## Previous release check

We rebuilt v0.9.0 from tag commit b1cfb3e8 and alternated the two servers on Nanbeige for a separate set of three pairs. The order was release then preview, preview then release, release then preview. The release used the same build command. Both servers retained DFlash2.

| Nanbeige | Prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| v0.9.0 | 75.84 | 9.06 | 18.00 | 8.83 | 37.77 |
| Preview | 75.73 | 9.32 | 17.98 | 7.94 | 37.72 |

Cold edit measured 10.1% lower in the preview. Nanbeige does not select the new MiniCPM5 policy. The cause of this difference remains unresolved. The previous-release regression gate is open.

In the JSON, M and N identify the two models. The queue runs are the preview, queue-paired runs are the separate Nanbeige comparison, and base and plain are the diagnostic runs on 59f0b6c8. The preview binary preceded the addition of the replay test and a barrier-count diagnostic correction for non-divisible thread partitions. The measured four workers split 16 experts evenly. No decode logic changed after measurement.
