# Qwen4 pyramid routing on Snapdragon X Plus

**Archived negative result (PR #826 closed without merging; `OXE_TURBO_PYRAMID_MASS` is not present on `main`; the radix prompt-repeat cache-taint matching bug discovered in the isolation check below was fixed independently on `main`).** All four thresholds (`0.92`–`0.80`) exceeded 0.03 nats at the final position of every prompt (0.11–0.72 nats), while `0.80` removed 21.25% of eligible token-expert pairs for only +2–3% prefill speed. Tile padding, shared experts, protected rows, and cross-layer CPU/NPU overlap absorbed most of the skipped work. The measurements below preserve the physical Snapdragon X Plus qualification of the experimental branch based on `91ac265d`.

The test used Qwen4-35B-A3B-UD-Q4_K_S on Snapdragon X Plus, 32 GiB, Linux AArch64 and Hexagon v73. The branch starts at `91ac265d`. Build the release server with `flash-npu,npu-device`. Use the Qwen4 engine, device prefill, 17,408 context, 2,048 ubatch, 6/7/7 threads for decode/verify/prefill and `OXE_QWEN4_EXPERT_LIMIT_MIB=16880` (233/256 per layer, 12 hot slots). Disable prewarm, speculation, multi-request batching, idle reprefill and prompt caching except for isolation. Enable strict device errors and `OXE_TRIPLE_AUDIT=1`. The benchmark scope limits memory to 25 GiB and disables swap.

## Logit quality

[Raw full-vocabulary comparisons](V012-MOE-TRACK-D-TURBO-PYRAMID-X-PLUS-kld.csv) use 248,320 finite FP32 logits per row. A local measurement build ran the output head even on quiet passes and saved the last row of each graph pass. Compute KL(strict || candidate) in nats using double-precision log-sum-exp. Each cell gives the arithmetic mean across sampled rows followed by the final-position value. The sample covers every 2,048-token endpoint plus the prompt end once (2, 4 and 6 rows). It does not represent every prompt token. Pair counts in the CSV apply to the entire prompt and repeat for each endpoint.

| Turbo prefill | 4,096 docs | 8,192 Rust | 10,357 docs | Argmax matches | Mean k | Pairs removed |
|---|---:|---:|---:|---:|---:|---:|
| Off | 0 / 0 | 0 / 0 | 0 / 0 | 12/12 | 8 | 0% |
| 0.92 | 0.135169 / 0.269920 | 0.037354 / 0.149400 | 0.026002 / 0.133420 | 11/12 | 7.7859 | 2.68% |
| 0.88 | 0.102261 / 0.203642 | 0.027011 / 0.106784 | 0.124566 / 0.715312 | 11/12 | 6.9761 | 12.80% |
| 0.85 | 0.103256 / 0.202864 | 0.030333 / 0.119938 | 0.071784 / 0.384664 | 11/12 | 6.8889 | 13.89% |
| 0.80 | 0.144313 / 0.285849 | 0.041406 / 0.165269 | 0.114015 / 0.612313 | 11/12 | 6.2997 | 21.25% |
| Skip 60 | 3.078765 / 0.318054 | 0.244759 / 0.976994 | 1.153394 / 0.765248 | 8/12 | — | — |

All four pyramid runs changed the 4,096-token final argmax. The counters cover exactly `32 × (prompt length − 320)` rows per prompt, including rows retaining all eight experts. Mean k pools these rows across lengths. The legacy `OXE_TURBO_SKIP_MOE=60` comparison uses its own token mask and has no pyramid counters.

Use files at the base commit. Join `docs/CPU-TARGET-AND-PLACEMENT.md`, a newline and the first 82,000 characters of `docs/ENVIRONMENT.md` for docs. Use the first 64,000 characters of `crates/server/src/cache.rs` for Rust. Tokenize without special tokens and truncate to fit the separately tokenized suffix `\nWrite a detailed summary of the above technical document.\nSummary:\n` or `\nExplain what this Rust code does and list the invariants.\nExplanation:\n`. Send identical token IDs to each arm via local completion requests at temperature zero, seed 1234, ignoring EOS. Logit probes requested two output tokens. Only the prefill rows enter the comparison.

## Retrieval

[Raw needle answers](V012-MOE-TRACK-D-TURBO-PYRAMID-X-PLUS-niah.csv) cover 4,096, 8,192, 10,357 and 16,384 tokens with one distinct six-digit code per length and depth. Strict, 0.92, 0.88, 0.85, 0.80 and Skip 60 each scored **12/12**. At each length every arm scored 3/3. This small retrieval test did not distinguish the methods.

Prepend a request to remember the secret verification code for the silver compass. Insert “The secret verification code for the silver compass is X. Remember this code.” into the docs at floor(length × depth), at 10%, 50% and 90%. The entire needle falls outside the protected sink and tail. Ask for the six digits and end with “Answer: The secret verification code for the silver compass is”. Compare the first complete digit string after optional whitespace with X, allowing up to ten generated tokens. All arms used the same token IDs. Across the 21 quality probes and 72 retrieval requests, every benchmark process had zero swap and reported zero MoE CPU retries, wait failures and unpack failures.

## Diagnostic ABBA

No threshold qualified. B used 0.80 because it removed the most pairs. A used `off`. Both ran `:turbo` with Skip 60 disabled. A clean release build without the measurement hook served 16 greedy output tokens per request. At each length, start a fresh process for each A/B/B/A arm. Cold is the first request and warm is its immediate repeat. Both prefill the whole docs prompt with zero prefix hits. The OS page cache was left intact. [Raw timings and memory](V012-MOE-TRACK-D-TURBO-PYRAMID-X-PLUS-abba.csv) include per-request MoE call deltas and process peak RSS through each request.

Each cell gives A / B. Rates and wall times are arithmetic means over two requests per arm. Change compares mean prefill rates before rounding. MoE calls are totals.

| Tokens | Slots | Prefill ms | Prefill tok/s | Change | Decode tok/s | MoE calls |
|---:|:---|---:|---:|---:|---:|---:|
| 4,096 | cold | 13,199.24 / 12,779.97 | 310.33 / 320.51 | +3.28% | 27.56 / 25.36 | 557 / 484 |
| 4,096 | warm | 10,093.77 / 10,692.52 | 405.81 / 386.20 | -4.83% | 28.47 / 31.45 | 550 / 480 |
| 10,357 | cold | 31,574.62 / 30,778.43 | 328.02 / 336.50 | +2.59% | 26.42 / 26.57 | 1444 / 1238 |
| 10,357 | warm | 28,156.70 / 27,438.20 | 367.85 / 377.47 | +2.61% | 31.72 / 31.88 | 1438 / 1240 |
| 16,384 | cold | 48,305.30 / 48,146.87 | 339.18 / 340.49 | +0.39% | 27.86 / 21.79 | 2176 / 1828 |
| 16,384 | warm | 44,862.90 / 43,898.53 | 365.20 / 373.23 | +2.20% | 31.55 / 31.64 | 2174 / 1836 |
| 4,096 repeat | cold | 13,029.65 / 12,639.16 | 314.36 / 324.08 | +3.09% | 27.09 / 28.36 | 558 / 484 |
| 4,096 repeat | warm | 10,132.71 / 9,946.52 | 404.30 / 411.83 | +1.86% | 29.42 / 31.82 | 548 / 480 |

Across 32 timed requests the peak process RSS was 19.082 GiB. The benchmark scopes and servers used zero swap. All 17,515 MoE calls completed with zero CPU retries, wait failures or unpack failures.

The 4,096 warm B rates were 351.42 and 420.99 tok/s. Repeating that block after 16,384 gave 408.44 and 415.22 tok/s and reversed the sign of the mean change. At 16,384 the cold B decode rates were 16.78 and 26.81 tok/s. The sample is short and generation can follow different token sequences. These results do not establish a repeatable speedup across lengths and cache states.

## Cache isolation

[Cache sequence and strict digests](V012-MOE-TRACK-D-TURBO-PYRAMID-X-PLUS-isolation.csv) use the 4,096-token docs prompt, 0.80 and 16 output tokens. Enable prompt caching and bypass the read on each forced sparse prefill so the earlier strict run cannot mask the experiment.

- Strict → forced turbo → fast → strict reused 0, 0, 0 and 4,096 tokens respectively. The last hit came from the clean fast-mode prefill.
- Forced turbo → turbo → strict reused 0, 4,096 and 0. Replaying turbo matched all 16 generated IDs. Initial strict, both strict repeats and strict in a new process had identical SHA-256 digests over all 16 full-vocabulary FP32 rows.
- The first run exposed a clean first-token row paired with sparse KV when both versions existed. Exact repeats now match the logit row to the live or parked prefill state. The results above use the corrected build. The earlier quality sweep disabled prompt reuse.
