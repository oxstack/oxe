# M4 Pro release gate after rebasing #323

**Keep the 24,576-row path and checkpoint reuse opt-in.** The Q3 cold-edit dip is fixed. The first and second three-pass sweeps both put Q4 4K prefill and code below v0.9.0 on median throughput. The paired differences change sign and are small, so these measurements do not establish a systematic slowdown. They also do not clear the requested zero-regression gate. The automatic limit remains 16,384 rows at 32 GiB of recommended working set. At 35 GiB or more use `OXE_METAL_QWEN_LONG=1` to test 24,576 rows, resident continuations and midpoint checkpoints. Set `0` to cap the chain at 6,144. The bounded macOS state reader remains independent of that flag.

[Measurements, output hashes, replay receipts and timing traces](V091-M4-PRO-REBASE.json) accompany this note. All rates are tokens per second. The first two rate columns measure whole-prompt throughput and the rest measure sustained decode.

## Why the cold edit varied

The speculative planner can finish the same edit with different accepted window sizes. The step encoder asynchronously advances the 30 recurrent layers on Metal after verification. At the end of generation the strict-mode reset calls `finish_recurrent()`. The previous implementation waited for that command, discarded its completion status and replayed all accepted rows again on the CPU before saving state. The cost depended on how many rows remained in the last window. A final singleton was cheap. A long final copy was expensive.

Three Q3 diagnostics per build used prose, code and a 192-token cold edit with tree and request timing enabled. In the instrumented pre-fix run ending with 23 accepted rows, the interval from the end of the decode loop through mode reset to entry into finalization took 143.13 ms. The speculation queue was empty. The final checkpoint itself took 19.00 ms. Two runs ending with a singleton took 2.35 and 2.38 ms at that boundary. With the fix, the **whole loop outside measured engine calls** took 1.40–2.42 ms in three runs. The JSON includes widths and accepted counts. Original #322 and #323 measurements lack these traces, so the exact last window of each historical run is unknown.

The fix exports the completed GPU state into the active CPU bank. It preserves the original GPU bank for rewind and retains CPU replay if no advance completed successfully. The model-free Metal step test compares shortened re-commits against both direct GPU recurrence and a CPU FP32 FMA reference for original widths 1–25.

## Scratch and ordering controls

Before changing recurrent export, Q3 cold-edit medians were 114.41 on v0.9.0, 114.87 with retained scratch and 113.94 with temporary growth above 4,096 rows. The latter reduced median process RSS immediately after the long request from 15,033 to 14,396 MiB. This is a process sample, not total Metal allocation. Two full opt-out runs gave 112.64 and 114.45. Omitting both prefills yielded 113.28–115.55 across six fresh processes including v0.9.0. One 30-second pause before the edit yielded 120.90 with retained scratch. A single cooldown cannot isolate thermal effects. The earlier 119.10 versus 118.77 short-only control used Q4.

Q4 prose and seeded medians were 67.99 and 78.73 with retained scratch, 68.52 and 81.42 with temporary growth, and 68.15 and 79.98 on v0.9.0. The final build includes both temporary growth and the recurrent export change. It performs no immediate replacement allocation on release.

## Paired qualification

| Sweep | Quant | Build | 4,096 | 16,320 | Prose | Code | Cold edit | Warm edit | Seeded |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| First | UD-Q4_K_S | v0.9.0 | 630.36 | 444.75 | 67.65 | 71.69 | 116.98 | 145.87 | 78.28 |
| First | UD-Q4_K_S | Fixed | 629.00 | 662.75 | 67.73 | 71.53 | 118.06 | 151.52 | 79.47 |
| First | Q3_K_XXS | v0.9.0 | 659.37 | 264.79 | 62.63 | 72.11 | 121.50 | 146.77 | 66.21 |
| First | Q3_K_XXS | Fixed | 658.83 | 648.45 | 61.97 | 72.54 | 124.53 | 154.05 | 66.65 |
| Repeat | UD-Q4_K_S | v0.9.0 | 632.50 | 446.78 | 68.65 | 72.22 | 117.42 | 145.78 | 78.84 |
| Repeat | UD-Q4_K_S | Fixed | 625.89 | 660.39 | 67.37 | 71.89 | 116.82 | 151.95 | 81.47 |
| Repeat | Q3_K_XXS | v0.9.0 | 660.62 | 263.53 | 61.55 | 72.85 | 114.95 | 145.59 | 66.59 |
| Repeat | Q3_K_XXS | Fixed | 658.92 | 649.31 | 63.09 | 72.39 | 124.42 | 154.21 | 66.74 |
| All seven | UD-Q4_K_S | v0.9.0 | 631.72 | 445.87 | 67.65 | 71.69 | 117.23 | 145.83 | 78.84 |
| All seven | UD-Q4_K_S | Fixed | 629.00 | 661.84 | 67.73 | 71.59 | 117.16 | 151.53 | 79.47 |
| All seven | Q3_K_XXS | v0.9.0 | 659.37 | 263.66 | 61.96 | 72.24 | 114.95 | 145.89 | 66.23 |
| All seven | Q3_K_XXS | Fixed | 658.92 | 648.45 | 61.97 | 72.39 | 124.52 | 154.06 | 66.65 |

Q3 cold edit won all seven pairs. The pooled median rose from 114.95 to 124.52 tok/s (+8.32%). Q4 4K prefill fell 0.43% and Q4 code fell 0.14% on pooled medians. Q3 4K fell 0.07% despite winning five pairs.

The first sweep matched a separate plain process on **42/42** strict requests. The same references matched **98/98** across all seven passes. The extra reversed pair per quant and the independent three-pass repeat are separate in the JSON. The two sweeps use opposite starting orders. Warm edits reused 985 tokens. Only the seeded case sampled at temperature 0.6 with seed 42. Each comparison covers prompt and output IDs, text, cache count, stop reason, length and truncation. The long schedule changes the continuation relative to v0.9.0. Its parity reference used the same Metal schedule as the candidate.

## Correctness and scope

The Q4 agent schedule reproduced **8/8** exactness SHA-256 receipts, token sequences, text and prompt hashes, and cache counts against a separate `--spec-type none` replay. The two restarts reused 8,275 and 16,456 tokens. All eight processes admitted 256/256 experts per layer. Runs without restart reuse or full residency were excluded and repeated. These were correctness checks only. There was no new llama.cpp speed comparison.

The Q4 trace covers 64 positions after 16,320 prompt IDs and 248,320 finite FP32 logits per position. Its SHA-256 matched the [previous numerical audit](V091-M4-PRO-7FOR7-SWEEP.md) byte for byte. The corresponding mean KL is 0.00250327 from independent FP32 and 0.00326222 from llama.cpp Metal. The reference engines were not rerun.

## Reproduction

Apple-M4-Pro, Apple M4 Pro 48 GiB, macOS 27.3, Rust 1.100.1, pinned production ggml with OpenMP_ROOT unset. Use the [previous workload and model pair](V091-M4-PRO-AGENT-8FOR8.md#reproduction-and-scope), fresh loopback servers and XDG caches, six seconds after preparing prompts, context 16,384 and no concurrent builds or downloads during performance runs. Clocks and system services were uncontrolled. The JSON maps each output index to its fingerprints. Quant 3 uses the checksum-verified GSQ-RCO first shard and the same second shard as quant 4. The builds use the Flash server release profile.

The measured fix was 982c5d59 on 419d22ed with the preview enabled. The final rebase onto 20f37d37 yielded 25e57a64 with unchanged qwen4exp and Qwen4 server engine, generation, cache and service source. The timing data predates that final rebase. The control labels are `base` for b1cfb3e8, `retain` for the rebased preview before scratch changes, `trimOnly` for temporary scratch alone and `off` for that binary with long mode disabled. Plain uses the corresponding candidate with speculation disabled.
