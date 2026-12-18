# PR #318 on Apple M2 Linux

**HOLD for default promotion. Keep OXE_ATTN_CERT_ZERO opt-in.** All measured token sequences and greedy receipts matched across arms. The default build missed the zero-regression gate and certification skipped no pages at any length.

Default Nanbeige prefill gained 2.53% at 16K while decode lost 6.65%. First-request 256-token prefill fell 12.73%. MiniCPM5 sampled decode fell 39.18% by median, despite identical draft counts and accepted counts. Major faults during the sampled request ranged from 2,088 to 109,822. Even below the 4K activation threshold the two PR arms varied widely. File paging and run variability limit attribution to the screened head or fusion. No extra warmed repeats were run.

At 32K the enabled build decoded 37.05% slower than main. Prefill dominated the request, so wall throughput rose 3.39%. This pair includes all PR changes and cannot isolate certification. At 4K and 16K the same binary with certification enabled lost 10.80% and 26.83% decode throughput versus disabled.

## Throughput in tokens per second

| Model | Request | Rate | Main | Default | On | Default vs main | On vs default | On vs main |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nanbeige | prefill | prefill | 78.454 | 68.469 | 72.533 | -12.73% | +5.94% | -7.55% |
| Nanbeige | greedy | decode | 8.573 | 9.196 | 8.928 | +7.27% | -2.91% | +4.15% |
| Nanbeige | greedy | wall | 7.311 | 7.758 | 7.572 | +6.10% | -2.39% | +3.57% |
| Nanbeige | sampled | decode | 7.677 | 7.826 | 7.551 | +1.94% | -3.51% | -1.64% |
| Nanbeige | sampled | wall | 6.650 | 6.767 | 6.547 | +1.76% | -3.24% | -1.54% |
| MiniCPM5 | prefill | prefill | 50.821 | 69.766 | 49.980 | +37.28% | -28.36% | -1.65% |
| MiniCPM5 | greedy | decode | 5.721 | 6.830 | 6.440 | +19.39% | -5.71% | +12.57% |
| MiniCPM5 | greedy | wall | 4.277 | 4.429 | 4.347 | +3.55% | -1.84% | +1.65% |
| MiniCPM5 | sampled | decode | 12.780 | 7.773 | 10.110 | -39.18% | +30.07% | -20.89% |
| MiniCPM5 | sampled | wall | 10.892 | 5.948 | 7.670 | -45.39% | +28.95% | -29.58% |
| Nanbeige 4K | greedy | prefill | 47.016 | 47.389 | 46.386 | +0.79% | -2.12% | -1.34% |
| Nanbeige 4K | greedy | decode | 6.448 | 6.282 | 5.604 | -2.58% | -10.80% | -13.10% |
| Nanbeige 4K | greedy | wall | 0.34751 | 0.34962 | 0.34037 | +0.61% | -2.64% | -2.05% |
| Nanbeige 16K | greedy | prefill | 21.579 | 22.126 | 22.156 | +2.53% | +0.13% | +2.67% |
| Nanbeige 16K | greedy | decode | 4.454 | 4.158 | 3.042 | -6.65% | -26.83% | -31.70% |
| Nanbeige 16K | greedy | wall | 0.04175 | 0.04277 | 0.04267 | +2.44% | -0.24% | +2.19% |
| Nanbeige 32K | greedy | prefill | 12.439 | — | 12.894 | — | — | +3.65% |
| Nanbeige 32K | greedy | decode | 3.049 | — | 1.919 | — | — | -37.05% |
| Nanbeige 32K | greedy | wall | 0.01210 | — | 0.01251 | — | — | +3.39% |

## Certification counters

The ceiling counts positions whose attention weights rounded to zero in every column of an eligible full cached chunk. A skipped page needs all 64 positions certified. No measured skip rate approached the 15% promotion threshold.

| Prompt | Zero positions | Ceiling | Skipped pages | Skip rate |
| --- | --- | --- | --- | --- |
| Nanbeige 4K | 3,848 / 44,695,552 | 0.008609% | 0 / 698,368 | 0.000000% |
| Nanbeige 16K | 79,684 / 178,782,208 | 0.044570% | 0 / 2,793,472 | 0.000000% |
| Nanbeige 32K | 128,584 / 357,564,416 | 0.035961% | 0 / 5,586,944 | 0.000000% |

## Exactness and host checks

All 26 completed servers exited cleanly. Each reported a scope swap peak of 0 B and measured 0.00% idle CPU. Peak process RSS reached 8.00 GiB. The release startup and environment documentation suites passed 14 and 2 tests respectively. Each row below has one common digest across all measured arms and passes. The short receipt repeat also reproduced the timed greedy output.

| Model | Request | Token SHA-256 | Receipt SHA-256 |
| --- | --- | --- | --- |
| Nanbeige | prefill | 4996b5eba97f6cc40fbbc349487bd165a273a406d8c4167da29b4edfdf21e622 | — |
| Nanbeige | greedy | 45d2b93c698c01aaef3e1599224f19d0ef057b07b0091393513ac382b4eec50b | — |
| Nanbeige | sampled | 7c61937e6a1955430d66f235589d1427828d7e2b32f4e7be1bdfa52aac36bf64 | — |
| Nanbeige | receipt | 45d2b93c698c01aaef3e1599224f19d0ef057b07b0091393513ac382b4eec50b | 6d0a67679959bb205a94758db6bf67583884ba6267da5cb16489a3615f25830a |
| MiniCPM5 | prefill | e6e2ab85822abfda5cf720ff1ebfcc14e889c6e584ddd69c5140d3f72ca72594 | — |
| MiniCPM5 | greedy | 6dc3a65f531c22fe9a4734063405ddee5f2b0ab1d69af91f7a492f9c0902ddf9 | — |
| MiniCPM5 | sampled | b41501088d017ac321399e292f051baa5df803a8ec8f473dc9264df7a622f3e8 | — |
| MiniCPM5 | receipt | 6dc3a65f531c22fe9a4734063405ddee5f2b0ab1d69af91f7a492f9c0902ddf9 | 5eed7fb0d2ab9ceb98ea31539dea0c9670cca71d8c4140ae8a0c65b67b9f7526 |
| Nanbeige 4K | long | 156a6427f18cdc47833c0a0411afa398d441a4c05d92ad961fe3979774f36ea6 | 9508155d33e9464399a8e6612a537888f503a4e73ee7664b3422c0ef3eef8ecd |
| Nanbeige 16K | long | 38c6f4f8250ea2b2f2774a51a5770c59d4755f7d4912f53ca370a46b13c1ec7f | 47541a3ebc4b590eae7c60a441b2a9c32ac13e3780b26169b2174efc035432b6 |
| Nanbeige 32K | long | fb167fa6f2a4fda85d24dd5034ed0bc88e3f1d563b0561b7e62e310d9bcd83ef | 822fb113e45ff440332f238c18bf5968fa4aab9129780ddce81e6338238c441d |

## How to reproduce

On 17–18 December 2026, air ran Arch Linux aarch64 7.3.0-11-1-ARCH on a 16 GiB Apple M2 MacBook Air with performance governors. The server used four decode threads on cores 4–7 and eight prefill threads on cores 0–7.

- Main is [1bed342b](https://github.com/oxstack/oxe/commit/1bed342b51fb3e68e50101d27e275183c6af29da), the pinned baseline at launch. Main advanced during the run. PR #318 was rebased from 7a787837 to 5980be24 on the pinned baseline. Both PR arms used [6cdc66ac](https://github.com/oxstack/oxe/commit/6cdc66ac7df23d468f1338366213e33a3a24414d). The original server warned about the flag and exited before the counter destructor ran. The measured build validates the flag and releases the index on shutdown. Two earlier 4K diagnostic runs without counters are excluded.
- Built with Rust 1.99.1 and `cargo build --release --locked --bin oxe-server -j3`. Copied both binaries out and removed `/tmp/oxe-target-318` before loading models. Each fresh server ran in a user scope with MemoryMax=9G and MemorySwapMax=0. Main had no OXE overrides except for long-run file backing. Default and On used `OXE_ATTN_CERT_ZERO=0` and `1` respectively. No page-cache flush or thermal normalization.
- Short tests used Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M and MiniCPM5-15B-A2.5B Q4_K_M with DSpark Q8_0, auto-discovered at depth seven and context 16,384. Each model ran three passes with arm orders Main/Default/On, Default/On/Main and On/Main/Default. Each server handled four serial strict `/completion` requests with EOS ignored, token IDs returned and prompt caching disabled. First came 256 IDs from 1024 through 1279 with two outputs. Next came the prose prompt in the JSON with 32 outputs, first greedy and then sampled at temperature 0.7, top_k 40 and seed 318. A separate greedy repeat requested `exactness=true`. Receipt requests retain logits and bypass screening. The screened head requires the MiniCPM5 architecture and packed Q6_K output geometry. Nanbeige sampled runs check compatibility. No hit counter establishes how often the screen succeeded.
- Long tests used Nanbeige, one fresh server per arm and length, `--ctx-size` equal to input length plus 256, `OXE_WEIGHTS_BACKING=file` and `--spec-type none` on all arms because tree verification is excluded from certification. Each server handled one uncached greedy request for 32 tokens with a receipt. Concatenate the pinned main README.md and docs/ENVIRONMENT.md with no separator, repeat twice, then use `/tokenize` with `add_special=true`. Truncate the token prefix to leave room for the separately tokenized suffix `\n\nSummarize the main features of oxe in plain English.\n\nThe engine` without added special tokens. Send the concatenated ID array. Run orders were On/Main/Default at 4K, Default/On/Main at 16K and Main/On at 32K. The 32K default run was stopped by SIGTERM early in prefill to meet the time budget. It contributes no measurement.
- Rates use server prompt and predicted tok/s. Wall throughput divides output count by monotonic client seconds for the entire HTTP completion including prefill. Deltas use unrounded rates. Short rows show three-pass medians. Long rows are single observations. SHA-256 covers the compact JSON integer array with no whitespace. The server receipt covers position, token and top-1 FP32 score. Neither receipt parity nor a single matching seeded sample establishes full-vocabulary or distributional equivalence.
- [Raw JSON](V091-AIR-R2A-CERT-ZERO.json) includes binary and GGUF hashes, pass order by Unix start time, IDs, receipts, request timing and memory. Memory values from /proc are KiB. Major faults and CPU ticks are cumulative per process. The scope swap peak is in bytes. Idle CPU uses five seconds of process ticks after two seconds of rest. Counter tuples list skipped pages, eligible pages, zero positions and total positions in that order.
