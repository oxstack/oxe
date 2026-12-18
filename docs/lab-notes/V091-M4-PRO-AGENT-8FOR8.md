# Qwen4 agent turns on Apple M4 Pro

The [rebased release check](V091-M4-PRO-REBASE.md) supersedes the cold-edit diagnosis and reports two three-pass sweeps plus a balancing pair. The original agent timings below remain historical.

[Preview 1fd35988](https://github.com/oxstack/oxe/commit/1fd359888007377d817b326b36ebff35b542557c) won **5 of 8** agent turns against llama.cpp v1.2.0. Both edits used recurrent checkpoints. Both appends still lost and the 8K restart trailed by 25 ms. The requested 8/8 and zero-regression gates remain open. [Raw timings, hashes and per-pass results](V091-M4-PRO-AGENT-8FOR8.json) include the unsuccessful comparisons.

## Agent turns

One paired run on Apple-M4-Pro, a 48 GiB M4 Pro running macOS 27.3, using Qwen4-35B-A3B UD-Q4_K_S. Values are milliseconds to the first streamed token. The winner uses total latency, including explicit llama.cpp slot restoration on restart. The oxe request includes its restore. Neither restart includes process launch. Prefix columns count tokens reported by each engine.

| Turn | Input | oxe prefix | llama prefix | oxe | llama request | llama restore | llama total | Winner |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 8K cold | 8192 | 0 | 0 | 13046.1 | 15600.3 | 0.0 | 15600.3 | oxe |
| 8K append | 8246 | 8192 | 8188 | 304.9 | 262.4 | 0.0 | 262.4 | llama.cpp |
| 8K edit | 8275 | 4096 | 0 | 6902.7 | 15820.1 | 0.0 | 15820.1 | oxe |
| 8K restart | 8299 | 8275 | 8271 | 316.1 | 243.1 | 47.9 | 290.9 | llama.cpp |
| 16K cold | 16373 | 0 | 0 | 26671.1 | 32041.6 | 0.0 | 32041.6 | oxe |
| 16K append | 16427 | 16373 | 16369 | 344.2 | 262.0 | 0.0 | 262.0 | llama.cpp |
| 16K edit | 16456 | 8192 | 0 | 13944.5 | 33249.0 | 0.0 | 33249.0 | oxe |
| 16K restart | 16480 | 16456 | 16452 | 340.6 | 254.7 | 94.9 | 349.6 | oxe |

The initial #322 measurements for the 54-token append were 610.5 and 673.0 ms. Prompt time accounted for 589.0 and 650.3 ms, including 3.3 and 2.0 ms of restore and 211.4 and 96.8 ms of checkpointing. The hybrid path ran without a resident chain. A duplicate park write took about 203 and 92 ms. The preview skips that write when a matching off-lock head is in flight and the shared prefix has a snapshot. Checkpoint time fell to 4.5 and 8.6 ms. The 54-row Metal chain alone took 252.7 and 260.6 ms, exceeding the 200 ms goal before queueing, restoration or output processing.

The 24-row restart used 178.6 and 183.7 ms of GPU time plus 98.0 and 118.7 ms of restore. A cold restore can verify up to four blocks concurrently. The earlier 8K versus 16K inversion did not repeat. Both the restore time and the competing slot-load time varied across runs.

An edit shared about 54% of the prompt. Rewinding KV alone cannot recover the recurrent state. The preview saves one midpoint snapshot rounded to a 4,096-token boundary for eligible raw requests with turn caching. It reuses 4,096 or 8,192 tokens and runs the remaining 4,179 or 8,264 rows on Metal. At the measured 16K edit rate even the remaining suffix takes over 13 seconds. The sub-8-second goal remains unmet. A separate uncached development check logged a single 40-layer chain at 16,456 rows and base zero. Its timing overlapped development work and is excluded.

## Strict replay

All eight token arrays and exactness receipts matched separate plain processes with the same schedule, backend and KV layout. All processes loaded 256 experts per layer. System background activity slowed the plain 8K run, which contributes only to correctness. The different prompt schedule can change logits relative to #322. These checks establish same-backend replay, without establishing bitwise equivalence to older schedules.

| Turn | exactness_sha256 | Plain match |
|---|---|---|
| 8K cold | 0d3b5e66984bc6580c3a27bf95eedf882462cde28286c93b97db603771ba49f0 | yes |
| 8K append | cb77614b76d590bf432f66eafec838c0657ee29b1b0561f8b0cdf98a4e83891d | yes |
| 8K edit | 65c641a1d1e9b62efb7dba75ae838040ce61ee4913361539c47ccb989d303e11 | yes |
| 8K restart | 0d3c2b4f487e0e9caf86cae24b850dd550a2cb9e4a86bdd185fea8ae11cd6f6b | yes |
| 16K cold | ec3f187f65c67af38f148cfe3fda5c983c88e6c8fad77fa3867f8dc3bc39c581 | yes |
| 16K append | 555147530a3b2ce5b79d9ae7407766b7f712a63c12481a0a68769b2b6510db60 | yes |
| 16K edit | 0381b6d79296aa2f9071c420fb7b468959469dce1096a565d543518418fe41c3 | yes |
| 16K restart | 90a21644104cb20940b78399d2f0d2acc1f6074051248770400cab243768cb88 | yes |

## Three-pass release comparison

Median tokens per second from three fresh processes per column per quant. The first two rows per quant measure whole-prompt prefill, the remaining five sustained decode. Negative deltas are retained without a noise allowance. The measured preview is opt-in. The #322 column uses its automatic default.

| Quant | Workload | v0.9.0 | #322 | Preview | vs v0.9.0 | vs #322 |
|---|---|---:|---:|---:|---:|---:|
| UD-Q4_K_S | 4K | 644.61 | 639.77 | 644.49 | -0.02% | +0.74% |
| UD-Q4_K_S | 16K | 456.54 | 667.70 | 666.77 | +46.05% | -0.14% |
| UD-Q4_K_S | Prose | 68.42 | 67.56 | 67.56 | -1.27% | -0.01% |
| UD-Q4_K_S | Code | 72.14 | 71.61 | 71.53 | -0.85% | -0.11% |
| UD-Q4_K_S | Cold edit | 117.02 | 116.90 | 117.21 | +0.16% | +0.26% |
| UD-Q4_K_S | Warm edit | 145.76 | 145.93 | 145.87 | +0.08% | -0.04% |
| UD-Q4_K_S | Seeded | 79.49 | 77.88 | 78.42 | -1.34% | +0.70% |
| Q3_K_XXS | 4K | 659.10 | 660.05 | 660.59 | +0.23% | +0.08% |
| Q3_K_XXS | 16K | 265.78 | 650.15 | 649.30 | +144.30% | -0.13% |
| Q3_K_XXS | Prose | 62.87 | 62.23 | 61.88 | -1.56% | -0.56% |
| Q3_K_XXS | Code | 71.83 | 72.89 | 72.40 | +0.80% | -0.67% |
| Q3_K_XXS | Cold edit | 120.74 | 114.64 | 114.70 | -5.01% | +0.05% |
| Q3_K_XXS | Warm edit | 146.80 | 146.26 | 145.24 | -1.06% | -0.70% |
| Q3_K_XXS | Seeded | 65.57 | 67.27 | 66.33 | +1.17% | -1.39% |

Each quant matched plain decoding in **21/21** requests, including all three seeded runs. At the context boundary the standard 16,320-token prompt returned all 64 output IDs and flagged truncation. Q3 cold edit ran at 114.70, 115.08 and 114.59 tok/s. The corresponding #322 passes produced 121.09, 113.26 and 114.64, and v0.9.0 produced 120.74, 121.59 and 113.76. This variation crosses builds. The slowdown appeared without a concurrent model download, and three passes do not establish a cause.

## Reproduction and scope

* Build with Rust 1.100.1, production ggml and `OpenMP_ROOT` unset, following the [standard sweep](V091-M4-PRO-7FOR7-SWEEP.md). Use v0.9.0 at b1cfb3e8, #322 at 601f7e63 and this preview. Q3 uses the GSQ-RCO-Q3_K_XXS first shard with the same second shard as UD-Q4_K_S. The JSON includes shard and binary hashes. All 20 standard processes reported 256/256 experts per layer.
* Enable `OXE_METAL_QWEN_LONG=1` only for the preview and its plain process. A recommended working set of at least 35 GiB admits 24,576 rows, including the existing prefix. Default admission stays at 16,384 on devices with at least 32 GiB recommended. Smaller devices retain the 6,144 limit. The v12 state identity includes the row limit and KV layout. The duplicate-write check and bounded macOS cold reads are independent of the preview switch.
* Run [bench_agent_ttft.py](../../tools/bench_agent_ttft.py) with `--exactness --model "$MODEL" --oxe "$OXE" --llama "$LLAMA" --output "$OUT" --cache-dir "$CACHE"` using llama.cpp v1.2.0 at 7b923e60. Repeat the oxe schedule with `--spec-type none`. Both use 20,480 context positions. The harness freezes history between turns.
* Use [live.py](../../tools/lab/m4-night/live.py) prompt preparation at v0.5.18 with the first 16,288 and last 32 IDs for the long case. Start fresh XDG caches on loopback with model and port, wait six seconds after prompt preparation and send nonstreaming requests. Only the repeated edit uses prompt caching. Sample at temperature 0.6 with seed 42 and use greedy decoding otherwise. Pass order per quant after plain was v0.9.0, #322, preview, preview, v0.9.0, #322, #322, preview, v0.9.0. There were no concurrent builds or model downloads. Filesystem cache, system services and clocks were uncontrolled.
* The [full vocabulary comparison](V091-M4-PRO-7FOR7-SWEEP.md) used 64 teacher-forced positions after 16,320 Q4 prompt IDs. The final Metal trace was finite and byte-identical to the trace used for comparison. Mean KL to the candidate was 0.00250327 from FP32 and 0.00326222 from llama.cpp Metal. WY maxima across 30 layers were 0.00006735325 for state and 0.00000491738 for output. Minimum grouped cosine across 117 prefill bands was 0.999601615. These numerical audits cover the fresh Q4 schedule. Continuations were checked by replay and synthetic Metal tests.
* Both Metal scripts passed, including short Q8 panel byte comparisons, QSA selection and route splitting. Rust library tests passed for server (547 active, 54 ignored) and qwen4exp (220 active, seven ignored). Formatting, pinned workspace Clippy excluding qwen4exp, server Flash Clippy, environment documentation tests and the tree scan passed.

## Uncached ceiling checks

The final binary processed the 16,456-token edit with no prefix hit in one 40-layer chain at 641.51 prompt tok/s. Prepending the first 8,120 IDs of the same prompt yielded 24,576 rows, again with zero reuse and a single 40-layer chain at 638.06 prompt tok/s. These two nonstreaming checks used 26,624 context positions, eight requested outputs and disabled prompt caching. They are separate from the paired TTFT comparison.
