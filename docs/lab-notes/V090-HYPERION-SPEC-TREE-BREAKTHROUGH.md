# Native Qwen4 speculative trees on Snapdragon X Plus

The experiment is opt-in. Set `OXE_MTP_TREE=10` and start the flash-enabled server with `--engine qwen4 --draft-model none --spec-type mtp --spec-draft-n-max 5`. The width setting accepts 6 through 16 including the anchor. Context, graph capacity, expert residency and available proposals can reduce the actual width. The native head and an external DFlash2 draft use separate paths.

## Planning

Each visited parent supplies a binary observation for each of its proposed children. The estimate for a rank and probability quintile is (hits + 8p)/(observations + 8), with p from the current head. Greedy and sampled counts are separate. Unvisited parents supply no evidence. The prior and beam ratio are experimental. They need validation on larger workloads.

At each depth the draft expands up to three competitive siblings at the first level and two thereafter. Each lane sees committed history, its own ancestors and its own temporary cell. The root is retained. The next cycle repairs the remaining committed MTP history from verified target hidden states. A bounded scan of the last 512 current tokens tries identifier rebinding against matching syntax. Cross-turn hints use the existing scoped store and key checks.

For a fixed candidate set and width, the expected committed length is one plus the sum of joint probabilities of reaching selected children. This follows by linearity of expectation over path indicators. Since child scores never exceed parent scores, taking the largest scores with parent-first ties gives a feasible prefix-closed maximum for those estimates. The planner compares predicted tokens per millisecond across prefixes using draft elapsed time and the sibling-aware verify cost. The six-row floor when feasible prevents a single noisy timing from collapsing all later rounds. The beam search and cost estimates do not guarantee globally optimal throughput.

## Exact sampling

The previous fixed-seed path already used target CDF draws. The sparse collision gate applied only to unseeded sparse proposals. This experiment uses the existing point-proposal verifier for both. It draws no random numbers during planning.

Condition on the previously emitted target prefix. Let P be the filtered target law at that row and S the set of active child IDs. A single uniform selects the token using the same CDF intervals as serial sampling. For a deterministic first child c, the Leviathan acceptance probability is P(c). On rejection the conditional law is P(x)/(1−P(c)) for x different from c. Following the matching sibling simply reuses that residual draw. Equivalently the reuse probability is P(S), and a miss has distribution P restricted to the complement and normalized by 1−P(S). Zero-mass events require no division. Each token therefore has probability P(x). Induction gives the target sequence law, assuming identical target rows, filters, history and RNG state. No unvisited row consumes a draw. Floating-point differences between graph configurations remain an empirical parity question.

## Short live comparison

Linux aarch64, Snapdragon X Plus, Qwen4-35B-A3B UD-IQ3_S, CPU release build with `flash` from base `47211758` plus this experiment. Each arm started a separate server on loopback port 18095 with private home and cache, 1,024 context, one CPU thread for both phases, prewarming and echo off, no session RAM, a 4,096 MiB expert ceiling and a 12 GiB cgroup limit. The admitted arena held 62 of 256 experts per layer. Streaming capped verification at four rows even with ten requested. The processes ran under `MemorySwapMax=0`. Other builds were active and host swap was in use. Short outputs and CPU contention make these exploratory timings.

P disabled speculation per request. A used native MTP with maximum depth four. B requested the tree at depth five. Each process ran the same five prompts in order using the completion endpoint with 12 output tokens. Only Warm Edit reused a prefix (46 tokens). Sampled used temperature 0.6, seed 42, top-k 16, top-p 1 and min-p 0. All other cases were greedy. The accompanying JSON contains the prompts and SHA-256 of each returned token array serialized with Python json.dumps defaults.

The table pools verification steps and reports median server decode tok/s across A/B/B/A/A/B. Accepted counts exclude the anchor. Committed counts include it. Both count the full verified path before output-limit trimming, so the last step can exceed the remaining response budget.

| Workload | Accepted A → B | Committed A → B | Decode tok/s A → B |
|---|---:|---:|---:|
| Prose | 0.26 → 0.63 | 1.26 → 1.63 | 2.40 → 1.24 |
| Code | 2.00 → 2.00 | 3.00 → 3.00 | 2.17 → 2.14 |
| Edit | 2.36 → 3.00 | 3.36 → 4.00 | 2.57 → 2.68 |
| Warm Edit | 1.92 → 2.25 | 2.92 → 3.25 | 2.72 → 2.20 |
| Sampled | 0.38 → 0.83 | 1.38 → 1.83 | 2.76 → 1.76 |

All 24 greedy and six sampled responses matched P token for token. The maximum recorded process VmHWM was 7,223,340 KiB. Benchmark cgroups reported zero peak swap. After one second of settling, each process accumulated zero CPU ticks during a three-second idle observation (0.00% at timer resolution). No idle measurement was taken on the production service.

Only Edit improved both metrics. Extra MTP calls can cost more than the saved target steps. Keep the experiment disabled by default. These runs do not establish a Metal speedup or reproduce the reported Metal throttling rate. The short prompts do not isolate the effect of structural matching.

## Sampling and structural checks

Two tests each walk 50,000 trees with seed 42 and compare every visited draw to a serial sampler. Root total variation distance to the computed law was 0.00147 for synthetic logits and 0.00348 for the first Prose row's measured top eight log probabilities, renumbered and filtered at temperature 0.6. The measured test covers that truncated support. The statistical checks complement the coupling argument above. The slot test checks an identifier rename, an empty prompt, mismatched roles, an unbound identifier and workspace separation across keys and names.

## Six-row diagnostic

The repository's compile-time `T2B_BENCH=6` profile permits six verifier rows subject to per-layer expert capacity. The expert ceiling was 4,608 MiB. This run used the final trace-setting cache and startup validation. A single B diagnostic matched P on all five prompts. Conditional draft top-1 hits at depths 1 through 5 were 13/19, 9/14, 7/9, 6/7 and 6/6. Each JSON depth pair is [hits, observed parents]. Only reached rows with a draft contribute. For sampled output, agreement means matching the target draw. The small, selected deep sample is dominated by predictable code. Missing observations are [0, 0], including uninstrumented A curves.

A second A/B/B/A/A/B series used this profile for both arms with 69 of 256 experts resident per layer. All 30 responses again matched P. The highest VmHWM was 7,690,332 KiB. Peak cgroup swap and three-second idle CPU ticks were zero for every arm.

| Workload | Accepted A → B | Committed A → B | Decode tok/s A → B |
|---|---:|---:|---:|
| Prose | 0.22 → 1.17 | 1.22 → 2.17 | 2.63 → 1.68 |
| Code | 1.77 → 5.00 | 2.77 → 6.00 | 3.25 → 5.55 |
| Edit | 2.08 → 5.00 | 3.08 → 6.00 | 3.65 → 4.65 |
| Warm Edit | 1.47 → 3.33 | 2.47 → 4.33 | 3.64 → 3.53 |
| Sampled | 0.38 → 0.83 | 1.38 → 1.83 | 4.69 → 2.44 |

Each B Code and Edit run needed only two verification steps. This is too little evidence for a default change. The cold prose goal remains unmet. Testing longer, diverse inputs on an otherwise idle system with adequate resident expert capacity is required before drawing throughput conclusions.
