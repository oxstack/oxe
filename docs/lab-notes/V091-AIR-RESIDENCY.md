# MiniCPM5 and Nanbeige on a 16 GiB M2 MacBook Air running Linux

**Keep PR #314 in draft.** The preview beat llama.cpp on all ten median rates and v0.9.0 on seven. Nanbeige cold edit reached 9.40 tok/s, above the historical 8.83. Its code rate fell 4.8% against the fresh release median. Prefill and warm edit were also lower by 0.09% and 0.20% respectively. Three short runs cannot distinguish those small differences from noise or establish zero regression.

The [request data and counters](V091-AIR-RESIDENCY.json) include the measured [preview](https://github.com/oxstack/oxe/commit/5d4e88dcbd8b555be4c6ba0dc42c63732226f225), [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e87bd2bf68f46c5508694ddd1fd4309dd7) and [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf). These are three-pass medians in tokens per second on MiniCPM5-15B-A2.5B Q4_K_M and Nanbeige4.3-3B Q6_K. Anonymous RSS is the peak sampled every 50 ms. Total RSS is VmHWM. Both memory columns show medians.

| Model and build | Prefill | Prose | Code | Cold edit | Warm edit | Anon MiB | Total GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 preview | 59.95 | 15.75 | 18.85 | 14.25 | 73.93 | 301.8 | 7.907 |
| MiniCPM5 v0.9.0 | 35.43 | 5.59 | 5.92 | 8.34 | 66.20 | 988.4 | 8.164 |
| MiniCPM5 llama.cpp | 27.09 | 13.05 | 8.50 | 6.83 | 20.26 | 563.1 | 8.146 |
| Nanbeige preview | 76.73 | 9.20 | 17.66 | 9.40 | 37.66 | 4646.0 | 5.100 |
| Nanbeige v0.9.0 | 76.79 | 8.93 | 18.54 | 7.76 | 37.74 | 4646.1 | 5.100 |
| Nanbeige llama.cpp | 32.90 | 7.25 | 7.24 | 7.11 | 6.92 | 5952.0 | 7.709 |

## Scope after the preview

The revised Linux server checks the MiniCPM5 MoE GGUF size against `MemAvailable` once at startup. It reserves the usual 2 GiB THP margin plus 1 GiB for the automatic companion and its KV. Equality keeps the normal path. Only a target over that budget with an eligible automatic draft can switch to pressure SAM. Only its file-backed weights use selective warming, routed reads, the single-token queue and the longer local match threshold. The measurements above predate this change.

## Individual preview passes

| Model and build | Prefill | Prose | Code | Cold edit | Warm edit | Anon MiB | Total GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 preview 1 | 25.47 | 7.82 | 14.77 | 12.66 | 74.37 | 301.7 | 7.725 |
| MiniCPM5 preview 2 | 98.70 | 22.07 | 22.23 | 14.25 | 73.68 | 301.8 | 8.169 |
| MiniCPM5 preview 3 | 59.95 | 15.75 | 18.85 | 15.18 | 73.93 | 302.4 | 7.907 |
| Nanbeige preview 1 | 66.11 | 8.58 | 15.62 | 9.44 | 37.74 | 4646.0 | 4.904 |
| Nanbeige preview 2 | 77.55 | 9.28 | 17.66 | 9.28 | 37.37 | 4645.9 | 5.100 |
| Nanbeige preview 3 | 76.73 | 9.20 | 22.49 | 9.40 | 37.66 | 4646.0 | 5.100 |

### Nanbeige cold edit

The final preview cleared 8.83 tok/s in all three passes. The original paired result was 7.94 against 8.83 for v0.9.0. In the final pairs, the release itself ranged from 7.54 to 8.90. The earlier dense-warming and routed-prefill builds measured 7.87 and 8.60 medians against 8.80 and 9.23 respectively. All three builds leave Nanbeige's policy unchanged. The final result does not establish a lasting speedup.

Only Linux MiniCPM5 MoE sets the KV estimate that enables the pressure check. Nanbeige loaded DFlash2 at depth seven with 32 lanes and four verify threads on both builds. Its anonymous packed target bypasses file hints and the MoE queue. DFlash2 prices its tree using measured draft and verify time. In the final cold edits the preview drafted 55, 64 and 57 tokens against 81, 68 and 59 for the release. Both accepted 15, 16 and 15 respectively. The second pair read zero and 128 KiB during the edit. The data show variable speculative work and little disk traffic during those edits. They cannot isolate the cause of the original dip.

### MiniCPM5 experiments

We tested two cold starts per variant with zero resident packed pages confirmed by fincore. The control and random-advice variants ran in reverse order on the second pair. Dense warming alone ran separately. These are small diagnostic samples with varying system headroom.

| Startup advice | Prefill passes | Prose passes | Code passes | Cold edit passes | Major faults |
|---|---|---|---|---|---|
| Rebased control | 17.44 / 19.24 | 9.25 / 18.13 | 8.94 / 15.08 | 10.74 / 10.22 | 14,140 / 9,958 |
| Dense warming plus MADV_RANDOM | 11.30 / 12.11 | 8.03 / 8.40 | 8.98 / 10.17 | 9.01 / 14.45 | 746,612 / 756,680 |
| Dense warming | 19.58 / 20.16 | 10.10 / 19.63 | 12.13 / 19.07 | 15.09 / 10.12 | 9,805 / 20,668 |

The original PR had no MADV_RANDOM advice. We dropped that experiment after both prefill losses. The preview asks for single-expert tensors at startup, preserves kernel readahead and stripes requests for selected experts across workers after routing, including during prompt prefill. In the intermediate routed build, warm edit drafted 55 tokens for 30 accepts on every pass. The final MiniCPM5 SAM path uses the DSpark six-token local match threshold before checking workspace copies. Local SAM still runs if the workspace misses. This brought the initial three warm repeats to 73.24, 74.65 and 73.31 tok/s. All copies still require target verification.

The original preview's first pass measured 8.99 prose, 7.62 code and 5.23 cold edit. The final paired pass improved code and cold edit but missed prose. A separate cold-file run of the same final binary reached 15.57 prose. There is no reliable first-pass prose gain.

## How to reproduce

We built both oxe servers with Rust 1.99.1 on Linux 7.3.0-11-1-ARCH. Use Linux aarch64, four decode workers on cores 4–7 and eight prefill workers on cores 0–7, CPU only, with a 16,384-token context. Build each oxe revision with `CARGO_TARGET_DIR=/tmp/oxe-target-314p cargo build --release --locked --bin oxe-server -j4`, copy the server out and remove the target directory before inference. Launch fresh servers with only model and port, with the original companion next to each GGUF, under systemd user scopes with MemorySwapMax=0. Build llama.cpp in Release mode with native CPU support, static linking, UI and OpenSSL off. Use `-c 16384 -np 1 -t 4 -tb 8 -C f0 -Cb ff --cpu-strict 1 -ngl 0 --no-webui`, adding `--no-repack` only for MiniCPM5. oxe used the packed Btrfs cache and llama.cpp the original exFAT GGUF.

Replay the JSON inputs serially on /completion. Use the prompt timer for 128 IDs followed by two generated tokens. Use the prediction timer for 32 generated tokens on each remaining request. Cold edit disables prompt reuse. Only the immediate repeat requests reuse. oxe reused 122 and 123 prompt tokens respectively. Different generated tokens across engines can change expert traffic.

The final pairs ran Nanbeige then MiniCPM5, preview first, release first, then preview first. Before each launch the harness waited up to 45 seconds for the hottest sensor to fall below 55 °C. Before each oxe build's first MiniCPM5 pass it evicted only the packed target with POSIX_FADV_DONTNEED. Later passes shared the file cache. The three llama.cpp runs per model came from the earlier sweep, with the same inputs and hardware. The llama.cpp file cache and temperatures were uncontrolled. No global cache flush was used.

Both final oxe builds matched all 780 saved v0.9.0 plain greedy IDs each at temperature zero with EOS ignored. Every oxe request reported strict mode. All 18 comparison runs recorded zero process swap and zero CPU ticks over five seconds after two seconds of rest. This checks only the listed requests and cache schedule.

In the JSON, `polish.runs` holds the new data. M and N identify the models. Use `scoped1last` through `scoped3last`, `v0901last` through `v0903last` and `llama1` through `llama3` after the model letter. The suffix `test` identifies cold-file experiments, `pair` the intermediate routed build comparison and unsuffixed oxe runs the earlier sweeps. The original PR data remain in the top-level `runs` object.

## Earlier memory accounting

A separate 59f0b6c8 automatic run used DSpark at depth seven with 32 verify lanes. Its 996.48 MiB warm anonymous snapshot comprised 286.98 MiB of heap, 141.30 MiB in a large unnamed mapping, 567.59 MiB in smaller unnamed mappings and 0.61 MiB in named mappings. The 8,892 MiB packed target mapping contributed zero anonymous pages. The plain control reached 277.42 MiB. At readiness the difference was already 669.24 MiB. DSpark logged 494.6 MiB of repacked weights and 80.0 MiB of eagerly initialized KV. The remaining roughly 94.6 MiB at readiness includes other allocations and allocator retention that smaps cannot separate. Another 49.82 MiB of net difference accrued during requests. The earlier 1,006.2 MiB Wave 1D median has no equivalent allocation trace.

The preview skips automatic DSpark when the joint budget exceeds available memory. With SAM enabled it retains a 16-lane SAM verifier for copies, takes one step on a miss and keeps the same 448 MiB FP16 target KV capacity. Reported decode scratch drops from about 0.09 GiB to 0.05 GiB. These capacities do not correspond directly to resident bytes.
