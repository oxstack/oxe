# v0.9.1 release benchmark on Apple M4 Pro

18 December 2026 · Apple M4 Pro · 48 GiB unified memory · macOS 27.3 (26C62) · Metal · [oxe main at 8f76eb43](https://github.com/oxstack/oxe/commit/8f76eb438b2f25e3846583c85bf917a7427e8146) · [llama.cpp v1.2.0 at 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) · [per-request results, hashes and replay evidence](V091-APPLE-M4-PRO-FINAL.json)

Default oxe led llama.cpp on all seven Qwen4-35B-A3B UD-Q4_K_S throughput medians. It processed the 16,320-token prompt at **655.86 vs 506.49 tok/s** and decoded the repeated edit at **152.11 vs 43.54 tok/s**. Both oxe quantizations matched plain decoding on **21/21** requests each.

**The zero-regression gate remains open.** Three throughput medians fell below the [published v0.9.0 measurements](V090-APPLE-M4-PRO-FINAL.md) by less than 0.6%. Median peak process RSS increased for both quantizations. These are historical comparisons across sessions. Three runs cannot establish the cause or persistence of the differences.

## Three-pass medians

The first two rows measure whole-prompt prefill and the next five measure sustained decode, all in tok/s. Peak RSS is the median of process lifetime peaks in GiB. Percentages use the displayed values. The llama.cpp comparison uses identical Q4 weights and prompt IDs.

| Workload | oxe Q4 | llama.cpp Q4 | Change vs llama.cpp | v0.9.0 Q4 | Change vs v0.9.0 |
|---|---:|---:|---:|---:|---:|
| 4,096 input | 651.56 | 528.09 | +23.38% | 589.08 | +10.61% |
| 16,320 input | 655.86 | 506.49 | +29.49% | 398.99 | +64.38% |
| Prose | 68.80 | 43.74 | +57.29% | 68.39 | +0.60% |
| Code | 71.81 | 43.62 | +64.63% | 72.20 | −0.54% |
| Cold edit | 116.71 | 43.76 | +166.70% | 117.09 | −0.32% |
| Warm edit | 152.11 | 43.54 | +249.36% | 143.52 | +5.99% |
| Sampled prose | 79.59 | 43.73 | +82.00% | 75.14 | +5.92% |
| Peak RSS | 19.56 | 23.91 | −18.19% | 14.95 | +30.84% |

| Workload | oxe Q3_K_XXS | v0.9.0 Q3_K_XXS | Change |
|---|---:|---:|---:|
| 4,096 input | 662.87 | 659.89 | +0.45% |
| 16,320 input | 649.45 | 249.44 | +160.36% |
| Prose | 63.53 | 62.11 | +2.29% |
| Code | 72.60 | 72.46 | +0.19% |
| Cold edit | 122.83 | 114.62 | +7.16% |
| Warm edit | 154.54 | 145.17 | +6.45% |
| Sampled prose | 66.72 | 67.03 | −0.46% |
| Peak RSS | 15.63 | 15.14 | +3.24% |

The Q3 16K result is **+145.27%** against the 264.79 tok/s control from the [first rebase sweep](V091-M4-PRO-REBASE.md). The published final baseline was 249.44 tok/s. Q3 cold edits ranged from 121.25 to 124.70 tok/s. All three Q4 cold edits came in below the historical median, ranging from 116.47 to 116.95 tok/s.

## Q4 agent turns

One [agent harness](../../tools/bench_agent_ttft.py) pass per configuration with its own llama.cpp control. Lower TTFT wins. Times in ms start after server readiness and include explicit llama.cpp slot restore on restart. The oxe request includes restore. The tables pair **oxe / llama.cpp**. Decode rates are server-reported tok/s for the actual output lengths shown. Short replies and different continuations limit decode comparisons.

Default oxe won **5/8** turns. The 16,456-token edit exceeded the automatic 16,384-row Metal limit. Its log shows a 4,096-row initial chain. The default lost that edit and both appends. The 16K restart lead was just 6.5 ms.

| Default | Input | Cached | Output | Total TTFT ms | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| 8K cold | 8192 | 0 / 0 | 10 / 10 | 12,877.6 / 15,563.9 | 21.59 / 42.00 |
| 8K append | 8246 | 8192 / 8188 | 10 / 10 | 355.6 / 260.4 | 44.11 / 44.06 |
| 8K edit | 8275 | 0 / 0 | 13 / 20 | 12,993.9 / 15,798.7 | 29.55 / 42.32 |
| 8K restart | 8299 | 8275 / 8271 | 64 / 64 | 245.0 / 290.3 | 68.75 / 42.35 |
| 16K cold | 16373 | 0 / 0 | 10 / 10 | 26,088.7 / 31,737.6 | 20.58 / 40.79 |
| 16K append | 16427 | 16373 / 16369 | 5 / 13 | 410.3 / 266.0 | 46.52 / 40.58 |
| 16K edit | 16456 | 0 / 0 | 8 / 8 | 38,729.5 / 32,023.2 | 20.58 / 40.77 |
| 16K restart | 16480 | 16456 / 16452 | 64 / 48 | 309.4 / 315.9 | 21.01 / 43.49 |

The **24K preview** (`OXE_METAL_QWEN_LONG=1`) won **4/8** turns. Midpoint checkpoints reused 4,096 and 8,192 tokens on edits. The preview beat llama.cpp on both cold starts and edits, and trailed on both appends and restarts. The 24,576-row limit describes the enabled path. The longest input here was 16,480 tokens.

| Preview | Input | Cached | Output | Total TTFT ms | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| 8K cold | 8192 | 0 / 0 | 10 / 10 | 13,626.4 / 15,577.3 | 32.50 / 42.50 |
| 8K append | 8246 | 8192 / 8188 | 5 / 10 | 312.2 / 258.1 | 87.39 / 44.22 |
| 8K edit | 8275 | 4096 / 0 | 13 / 20 | 7,262.4 / 15,806.5 | 28.19 / 42.19 |
| 8K restart | 8299 | 8275 / 8271 | 64 / 64 | 328.5 / 294.8 | 75.51 / 42.40 |
| 16K cold | 16373 | 0 / 0 | 10 / 10 | 26,487.0 / 31,751.7 | 29.50 / 42.73 |
| 16K append | 16427 | 16373 / 16369 | 25 / 13 | 320.3 / 262.6 | 42.37 / 42.93 |
| 16K edit | 16456 | 8192 / 0 | 13 / 8 | 14,212.9 / 32,017.6 | 20.97 / 40.52 |
| 16K restart | 16480 | 16456 / 16452 | 64 / 48 | 344.5 / 310.5 | 66.44 / 42.87 |

Each timed oxe schedule matched its own separate `--spec-type none` replay on **8/8 turns** for input hashes, token sequences, output text hashes and cache counts. Both restarts reused 8,275 and 16,456 tokens respectively in each mode. An earlier untimed default replay admitted only 174/256 experts per layer on the 16K process and missed restart reuse. We excluded it and repeated the default replay with 12 seconds before each process. No timed pass was discarded. Outputs can differ across engines and between Metal schedules.

## Reproduction and checks

* Build pinned ggml with [build_ggml_prod.sh](../../tools/ci/build_ggml_prod.sh) and `OpenMP_ROOT` unset. Use Rust 1.99.0 and `cargo build --locked --release -p server --features flash --bin oxe-server`. Build llama-server with CMake Release, Metal on and OpenMP off. The pinned sources report `oxe-server 0.9.0` and `1.2.0-dev (build 1, commit 7b923e6)`. The linked revisions identify these builds.
* Use private APFS copies under `/private/tmp`. Q3 uses the [GSQ-RCO first shard](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf) verified by SHA-256. Both quantizations use the local UD-Q4_K_S IQ4_NL second shard. Reuse prepared R4 sidecars. All included oxe processes admitted 256/256 experts per layer. Builds and downloads finished before timing. OS caches, clocks and system services were uncontrolled.
* For the standard sweep start fresh loopback processes with isolated HOME and XDG caches, model and port 19963. Add `-np 1 -c 16384 -ngl 999 --no-warmup` for llama.cpp. After health and props wait six seconds. Use [live.py](../../tools/lab/m4-night/live.py) prompt preparation with thinking off and v0.5.18 workspace_sam.rs, retaining the first 16,288 and final 32 IDs for 16K. All seven input hashes match v0.9.0. The JSON records process order and each macOS wait4 peak after SIGTERM. RSS excludes some unified memory costs.
* Send nonstreaming `/completion` requests in table order with 64 outputs per prefill, 128 prose, 160 code, 192 per edit and 48 sampled. All returned the requested count. Both engines flagged truncation at 16,320 + 64. Only the warm edit enables caching and repeats the edit session, reusing 985 tokens on oxe and 981 on llama.cpp. Use temperature zero except 0.6 with seed 42 for sampled prose.
* No timed request asked for exactness instrumentation. Compare each strict oxe pass with a separate same-backend `--spec-type none` process in identical order. Check prompt and output IDs, text, length, cache count, stop type and truncation. The 21 checks per quant include 18 greedy and three seeded replies. One seed cannot establish distributional equivalence. Standard hashes use little-endian uint32 IDs and compact UTF-8 JSON text with unescaped Unicode.
* Run `tools/bench_agent_ttft.py` without `--exactness`, using 20,480 context positions, frozen histories and up to 64 streamed tokens. Set HOME and the harness cache directory under the temporary root. Use the harness state and prefix paths, reasoning off and idle reprefill off on oxe, one slot with explicit save and restore on llama.cpp. Each restart uses a fresh process. TTFT excludes slot save and process startup. Agent hashes use the harness encoding.
