# v0.7.1 decode tiers on Apple M4 Pro

**The speed gate remains open.** 5/16 rows were ordered by median decode rate. 11/16 passed when allowing adjacent drops of at most 3% with overlapping sample ranges. This tolerance is a descriptive check, not a confidence interval. The measured build (`08a792be4441`, before the final rebase) matched [Wave 5 plain decoding](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) for all 16 strict requests in each of three passes. The 48 comparisons cover request and response SHA-256, finish reason and usage.

The [rebased decoding sources](https://github.com/oxstack/oxe/commit/3edc91319d8102f82e080e9764d9c79c5dc48e68) have identical server, model, Qwen4 and benchmark files. The last rebase incorporated image-generation changes and supervisor test cleanup.

## Three-pass medians

Decode rates are in tokens per second. HTTP wall times include prefill, in strict / fast / turbo order. The [144 observations](V071-MONOTONIC-FAST-TURBO.json) include cache counts, proposal counts, hashes, timings and execution order. Comparisons use unrounded rates.

| Model and request | Input → output | Strict | Fast | Turbo | HTTP wall ms |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 Summary | 2129 → 64 | 74.9 | 100.5 | 101.8 | 3038 / 2818 / 2784 |
| MiniCPM5 Prose | 32 → 128 | 117.0 | 128.0 | 126.6 | 1234 / 1141 / 1160 |
| MiniCPM5 Code | 44 → 160 | 116.0 | 118.0 | 121.6 | 1566 / 1536 / 1516 |
| MiniCPM5 Cold edit | 983 → 192 | 142.4 | 119.8 | 118.9 | 2444 / 2709 / 2729 |
| MiniCPM5 Warm edit | 983 → 192 | 212.5 | 215.3 | 217.7 | 905 / 894 / 883 |
| MiniCPM5 Long summary | 3942 → 64 | 84.1 | 90.4 | 90.1 | 4981 / 4755 / 4843 |
| Qwen4 Summary | 5548 → 64 | 68.3 | 81.1 | 84.0 | 8859 / 8886 / 8684 |
| Qwen4 Prose | 44 → 128 | 58.1 | 101.9 | 82.6 | 2506 / 1507 / 1824 |
| Qwen4 Code | 53 → 160 | 69.1 | 105.3 | 76.6 | 2582 / 1790 / 2421 |
| Qwen4 Cold edit | 985 → 192 | 156.5 | 155.5 | 158.0 | 3056 / 3168 / 3002 |
| Qwen4 Warm edit | 985 → 192 | 178.3 | 176.5 | 174.1 | 1079 / 1090 / 1105 |
| Nanbeige Summary | 2414 → 64 | 35.7 | 36.1 | 35.9 | 8175 / 8154 / 8192 |
| Nanbeige Prose | 54 → 128 | 42.9 | 42.2 | 41.2 | 3270 / 3317 / 3402 |
| Nanbeige Code | 65 → 160 | 39.2 | 41.0 | 39.6 | 4400 / 4219 / 4357 |
| Nanbeige Cold edit | 1066 → 192 | 57.4 | 58.7 | 55.5 | 6177 / 6091 / 6342 |
| Nanbeige Warm edit | 1066 → 192 | 89.5 | 90.7 | 91.1 | 2147 / 2119 / 2108 |

The five rows outside tolerance were MiniCPM5 cold edit, Qwen4 prose and code, and Nanbeige code and cold edit. For Qwen4 prose and code the reversal was between fast and turbo. Both still beat strict.

## What the measurements show

All three tiers returned the same edit text on all three passes for each model. Warm MiniCPM5 accepted 186/186 proposals and Qwen4 accepted 181/181 every time. Neither has room for more accepted proposals on this replay. MiniCPM5 cold fast drafted 214, 215 and 214 tokens, compared with 190, 214 and 185 in strict. Equal text did not imply equal work.

Nanbeige warm acceptance recovered to 183/198 in all nine observations. The earlier [single pass](https://github.com/oxstack/oxe/blob/6cecd50684c8f995d78c0eae6951d30463e6420f/docs/lab-notes/V071-MONOTONIC-FAST-TURBO.md) reported 176/279 and 169/275 for the relaxed tiers. The earlier weak-match gate and a different cold continuation both contributed to the investigation. Changing the gate alone still left warm diverging from cold.

Qwen4 was sensitive to request order. Fast prose ran at 61.0 tok/s when fast was first and at 117.3 and 101.9 when fast followed strict. The latter two fast responses matched strict and accepted 105 and 98 proposals, versus 64 when first. The tiers have separate session keys but share a running process. Three passes cannot isolate calibration, proposal history, output differences and machine load. The table does not establish a general speed ranking.

| Model | Peak RSS GiB | Idle CPU | Tokenization ms | HTTP remainder ms |
|---|---:|---:|---:|---:|
| MiniCPM5 | 10.28 | 0.0% | 0.172 | 1.408 |
| Qwen4 | 21.64 | 0.0% | 0.007 | 1.185 |
| Nanbeige | 5.61 | 0.0% | 0.007 | 1.218 |

RSS is the maximum macOS wait4 high-water mark over three servers per model, including mapped weights. Idle CPU is the largest change in process CPU time over five seconds after one second of settling, as a percentage of one core. Tokenization and HTTP remainder are medians across all timed requests for that model. Remainder subtracts prompt and generation times from client wall time. These measurements exclude SSE, proxies and Linux cgroups.

## Output checks

On the first pass each model and tier also received two short requests. All nine JSON responses matched the explicit get_weather object for Oslo, three days and metric units. No tool ran. All nine square functions compiled and returned 9, 0 and 49 for −3, 0 and 7. The evidence includes the prompts and responses.

The timed LRU request stops at 160 tokens. All 21 complete standard-library imports in the 27 fragments compiled independently. Nanbeige emitted no complete import in these fragments. A previous short-context turbo trial imported Vec from std::collections. All nine final Nanbeige code fragments matched the strict response hash. MiniCPM5 no longer emitted the nonexistent BuildStorage import. These checks do not validate complete LRU implementations or general tool use.

## What changed

* On Nanbeige, the relaxed workspace lookup yielded to live suffixes as short as three tokens, but the dense driver required six. Both now use six. Aligning those thresholds alone still produced a different opening on warm replay. Exact verification rejected earlier relaxed wording and spent work on failed proposals. Resident Apple Silicon Nanbeige now keeps the exact target in both relaxed tiers. Those paths cap static draft rows at 32,768 and 24,576 respectively. The full target vocabulary stays available.
* DSpark and DFlash2 verify greedy linear copies with all routed experts. The conditional head and the commit walk require an exact next edge. Qwen4 also restores full routing and attention for greedy SAM, hybrid and history-only verification, then restores the request settings. The horizon and tree policies can schedule proposals in all three tiers. Normal context, depth, sampler and output limits still apply.
* On wide DSpark models and fully cached requests with neural copy counters, greedy speculative requests with at least 256 prompt tokens start with full verification through the first block covering 16 generated tokens. A six-token echo of the first 256 prompt tokens extends protection. A verified SAM copy of at least four tokens also protects subsequent steps for 64 generated tokens, so a rename or indentation change need not switch back to a pruned target. The requested tier still controls KV taint. These guards cannot undo earlier approximate KV.
* The default MiniCPM5 middle-layer budgets are 12 experts in fast and 11 in turbo, out of 16. The maximum greedy margins are 0.50 and 1.10. Qwen4 retains floors of six and four out of eight, with margins of 0.80 and 1.90. Qwen4 turbo preserves its 32,768-row hot prefix. Both winner and candidate must permit a substitution. Import keywords and pieces containing `::` join the hard locks for controls, digits and logic. Other identifiers and common delimiters retain a 0.35 multiplier. A lock cannot guarantee a correct prediction.
* Prompt prefill used strict settings throughout. Strict prefix reuse and disk persistence stop at the taint boundary. The checks here cover same-backend greedy responses. They do not establish equal full logits, sampled distribution parity or performance on Snapdragon.

## Reproduction

This is an Apple M4 Pro preview on macOS arm64 with eight performance cores, four efficiency cores and 48 GiB unified memory. The measured preview used Rust 1.99.0 with release debug symbols disabled and the default 512 MiB session parking budget. Build with `CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --locked --release -p server --features flash --bin oxe-server`. Use the [model hashes, arguments and prompts](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and the [Wave 5 environment](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md#reproduction). The models are MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16 and Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M.

Start a fresh speculative server per model per pass with 16,384 context positions, seven requested draft tokens, Metal auto and one sequence. Wait for all 40 Qwen4 layers to prewarm. Use MiniCPM5, Nanbeige and Qwen4 for pass one, then rotate the first model to the end on each pass. Run the tiers cyclically with `--first strict`, `--first fast` and `--first turbo` for passes one through three respectively. Each tier gets summary, prose, code, cold edit and warm edit, plus the longer summary for MiniCPM5. Requests use nonstreaming loopback HTTP at temperature zero with thinking disabled. Only the warm edit requests caching, using the same session as the preceding cold edit. Timing includes generated text differences and can reflect order effects.

Use a fresh output path for each run. Replace `mini` with `qwen` or `nano` for the other models. The last command reads three saved runs offline.

```sh
git show v0.5.18:crates/server/src/workspace_sam.rs > wave5-source.rs
python3 tools/lab/macos/tiers.py mini wave5-source.rs mini-1.json --first strict
python3 tools/lab/macos/tiers.py mini --medians mini-1.json mini-2.json mini-3.json
```
