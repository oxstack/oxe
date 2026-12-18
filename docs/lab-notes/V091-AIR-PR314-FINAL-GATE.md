# PR #314 on air, 18 December 2026

**HOLD at `ff47d7bc`.** Nanbeige Prose missed the zero-regression gate. Its median fell 6.93% against [main](https://github.com/oxstack/oxe/commit/419d22ed6353758c5781b64abef8525b8e5c89aa). The [candidate](https://github.com/oxstack/oxe/commit/ff47d7bc8b4e441a0e6827d170d5eef2c4ff2f34) kept the expected model selection and improved the other nine medians. Three pairs cannot establish whether the Prose dip is reproducible. The first pair accounts for the largest loss. The second was nearly level and the third favored the candidate.

## Three paired passes with 4,096-token prefill

Rates are medians in tok/s. Memory is the median of per-process peaks in MiB, including startup. The [raw JSON](V091-AIR-PR314-FINAL-GATE.json) includes inputs, returned text and IDs, server timings, launch conditions, startup excerpts and memory counters.

| Model and build | Prefill | Prose | Code | Cold Edit | Warm Edit | Anon MiB | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 main | 65.07 | 3.57 | 4.11 | 4.94 | 49.27 | 1322.80 | 8290.53 |
| MiniCPM5 PR | 95.30 | 14.30 | 17.82 | 9.38 | 71.30 | 574.66 | 8084.12 |
| Nanbeige main | 46.48 | 8.99 | 18.52 | 7.48 | 37.70 | 5270.58 | 5847.61 |
| Nanbeige PR | 46.71 | 8.36 | 19.07 | 9.00 | 37.71 | 5270.23 | 5847.59 |

MiniCPM5 saved 748 MiB of peak anonymous RSS (56.6%). Code improved 4.33× and Warm Edit 1.45× using unrounded medians. Main varied from 18.46 to 83.13 tok/s on Warm Edit and won the first pair. The [earlier preview](https://github.com/oxstack/oxe/blob/ff47d7bc8b4e441a0e6827d170d5eef2c4ff2f34/docs/lab-notes/V091-AIR-RESIDENCY.md) used a 128-token prefill. Its 3.65× Warm Edit comparison used llama.cpp at 20.26 tok/s. Its 3.18× Code comparison used v0.9.0 at 5.92 tok/s.

### Individual timed passes in launch order

| Run | Prefill | Prose | Code | Cold Edit | Warm Edit | Anon MiB | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| N1pr314 | 46.94 | 7.19 | 19.07 | 9.00 | 37.74 | 5269.02 | 5846.36 |
| N1main | 46.08 | 8.99 | 18.52 | 8.01 | 37.76 | 5270.42 | 5847.61 |
| N2main | 46.48 | 9.02 | 17.15 | 7.48 | 37.70 | 5270.58 | 5847.81 |
| N2pr314 | 46.71 | 9.02 | 18.52 | 9.35 | 37.71 | 5270.73 | 5848.05 |
| N3pr314 | 46.07 | 8.36 | 20.86 | 8.02 | 36.33 | 5270.23 | 5847.59 |
| N3main | 46.86 | 7.88 | 21.78 | 7.06 | 37.36 | 5270.58 | 5847.52 |
| M1pr314 | 82.30 | 17.86 | 19.60 | 9.38 | 74.39 | 574.66 | 8084.12 |
| M1main | 63.08 | 3.57 | 4.99 | 4.94 | 83.13 | 1320.53 | 8351.12 |
| M2main | 65.45 | 5.41 | 3.54 | 5.47 | 49.27 | 1331.94 | 8290.53 |
| M2pr314 | 97.77 | 14.30 | 14.60 | 10.05 | 71.30 | 576.17 | 8026.56 |
| M3pr314 | 95.30 | 10.39 | 17.82 | 7.85 | 70.96 | 573.70 | 8136.42 |
| M3main | 65.07 | 2.88 | 4.11 | 3.01 | 18.46 | 1322.80 | 8271.98 |

## Gate and reproduction

- M denotes MiniCPM5-15B-A2.5B Q4_K_M. The 9,115,883,936-byte GGUF plus 3 GiB exceeded launch MemAvailable in all three PR runs. All logged the pressure decision with SAM enabled and skipped automatic DSpark. All main runs loaded DSpark.
- N denotes Nanbeige4.3-3B Q6_K. The architecture excludes it from `TightMiniCpm5::detect`. All six timed launches loaded DFlash2 with depth 7, 32 lanes and four verify threads. Matching startup configuration alone cannot establish equal throughput.
- The host was a 16 GiB Apple M2 MacBook Air running aarch64 Linux 7.3.0-11-1-ARCH. Both builds used Rust 1.99.1 and `CARGO_TARGET_DIR=/tmp/oxe-target-pr314-air cargo build -j4 --locked --release --bin oxe-server --features flash`. Both binaries were copied to /var/tmp and the target directory removed before inference.
- Fresh CPU servers used only `--model` and `--port` with adjacent companions, 16,384 context, four decode workers on cores 4–7 and eight prefill workers on cores 0–7. Each model ran PR/main, main/PR, PR/main. Before each build’s first MiniCPM5 launch the harness requested eviction of only the packed target using POSIX_FADV_DONTNEED. Later passes shared the file cache. Thermal state and available RAM varied. No cooldown or global cache flush was used.
- Replay JSON inputs in order on `/completion` with temperature zero, EOS ignored, returned tokens enabled and the `exactness` field omitted. Use prompt throughput for IDs 1024 through 5119 inclusive with two output tokens. Use prediction throughput for each 32-token decode. Only Warm Edit enabled prompt reuse, immediately repeating Cold Edit with 122 cached tokens for M and 123 for N.
- The systemd user scope used MemorySwapMax=0. The host had no swap configured. The harness read VmHWM, RssAnon and VmSwap from /proc every 50 ms and at request boundaries. Short anonymous peaks between samples can be missed. JSON memory counters are in KiB and read_bytes is cumulative.

## Greedy identity

All 15 pairs per model matched on both full returned text and ordered token IDs. After each model’s three pairs, one fresh main process with `--spec-type none` replayed all five inputs (runs M0plain and N0plain). Each reported depth zero. All 60 timed responses matched their respective plain reference, covering 780 generated IDs per build across the two models. All requests reported strict mode and all processes recorded 0 B swap. These checks cover only the listed greedy requests and cache schedule.

## Separate 128-token MiniCPM5 check

One additional main/PR pair used the earlier preview’s 128 prefill IDs (1024–1151) with the same four decode requests. Both launches requested packed-target eviction. Peak anonymous RSS fell from 983.3 to 301.6 MiB, reproducing the roughly 302 MiB footprint on this shorter schedule. Code rose from 6.97 to 19.60 tok/s and Warm Edit from 31.69 to 74.24 tok/s. All five response texts and ID sequences matched between builds. This single pair appears under `supplement_128` and is excluded from the gate medians and plain-reference counts.
