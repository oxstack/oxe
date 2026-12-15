# v0.7.1 decode tiers on Apple M4 Pro

**The speed target remains open.** Turbo beat strict on 14/16 requests. Only 7/16 had nondecreasing decode rates across all three tiers. Strict matched both fresh plain decoding and [Wave 5](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) on 16/16 request and response SHA-256 checks, finish reasons and usage. These checks cover greedy text on the same backend. They do not prove logit equality, sampling parity or Snapdragon performance.

## HTTP results

Decode in tok/s, higher is better. The last column shows client wall time in milliseconds in strict / fast / turbo order, including prefill. [Measurements and hashes](V071-MONOTONIC-FAST-TURBO.json) include request and response hashes, cache counts and per-request timings.

| Model and request | Input → output | Strict | Fast | Turbo | HTTP wall ms |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 Summary | 2129 → 64 | 77.6 | 114.5 | 114.3 | 2980 / 2707 / 3061 |
| MiniCPM5 Prose | 32 → 128 | 123.1 | 133.8 | 141.9 | 1173 / 1085 / 1043 |
| MiniCPM5 Code | 44 → 160 | 125.1 | 128.3 | 134.6 | 1435 / 1404 / 1359 |
| MiniCPM5 Cold edit | 983 → 192 | 140.6 | 171.4 | 168.0 | 2443 / 2178 / 2229 |
| MiniCPM5 Warm edit | 983 → 192 | 265.7 | 227.2 | 240.4 | 724 / 847 / 800 |
| MiniCPM5 Long summary | 3942 → 64 | 90.8 | 92.5 | 92.2 | 4807 / 4694 / 4702 |
| Qwen4 Summary | 5548 → 64 | 63.8 | 87.3 | 88.3 | 9490 / 8630 / 8616 |
| Qwen4 Prose | 44 → 128 | 56.1 | 60.8 | 61.9 | 2579 / 2384 / 2356 |
| Qwen4 Code | 53 → 160 | 65.3 | 64.0 | 72.9 | 2763 / 2787 / 2492 |
| Qwen4 Cold edit | 985 → 192 | 145.8 | 154.5 | 169.6 | 3042 / 2968 / 2911 |
| Qwen4 Warm edit | 985 → 192 | 169.6 | 164.8 | 185.2 | 1135 / 1167 / 1039 |
| Nanbeige Summary | 2414 → 64 | 35.7 | 34.8 | 37.4 | 8197 / 8222 / 8280 |
| Nanbeige Prose | 54 → 128 | 41.8 | 40.9 | 42.6 | 3346 / 3412 / 3286 |
| Nanbeige Code | 65 → 160 | 42.4 | 50.5 | 50.8 | 4083 / 3480 / 3466 |
| Nanbeige Cold edit | 1066 → 192 | 53.7 | 62.1 | 71.3 | 6401 / 5913 / 5549 |
| Nanbeige Warm edit | 1066 → 192 | 88.9 | 59.0 | 56.4 | 2162 / 3254 / 3403 |

Qwen4 returned identical text for all six edits. All tiers accepted 181 of 181 warm proposals, leaving no additional acceptance gain. Turbo gained 16% over strict on the cold edit and 9% warm. Fast still trailed strict warm. MiniCPM5 fast repeated its cold edit exactly after the routing change and improved from 117.8 to 227.2 tok/s warm. Strict remained faster. Turbo prose gains over fast were modest on both models.

Nanbeige’s warm edits accepted 183/198 proposals in strict, 176/279 in fast and 169/275 in turbo. Both relaxed repeats diverged from their own cold responses and spent more work on rejected proposals.

In separate same-session checks, each model handled a fast cold edit followed by a strict warm edit, then the same pair starting in turbo. All six strict responses reused exactly the prompt and matched plain decoding. This checks prompt replay. The unit tests cover tainted suffix and disk boundaries.

| Model | Peak RSS GiB | Idle CPU | Tokenization ms | HTTP remainder ms |
|---|---:|---:|---:|---:|
| MiniCPM5 | 10.26 | 0.0% | 0.164 | 1.336 |
| Qwen4 | 21.95 | 0.0% | 0.007 | 1.175 |
| Nanbeige | 5.61 | 0.0% | 0.007 | 1.212 |

Peak RSS is macOS wait4 per process, including mapped weights. Idle CPU is the change in process CPU time over five seconds after one second of settling. Tokenization and HTTP remainder are per-model medians across tiers. Remainder subtracts prompt and generation time from wall time. These direct measurements exclude proxy and SSE costs and Linux cgroup behavior.

## What the tiers change

The base model uses strict verification. Use `:fast` for everyday chat and `:turbo` for drafting ideas when changes to the response are acceptable. The order strict ≤ fast ≤ turbo is a throughput goal. Neither draft acceptance nor throughput is guaranteed to increase. A change in the target can change the entire continuation.

| Decode setting | Strict | Fast | Turbo |
|---|---:|---:|---:|
| Greedy margin, Qwen4 and Nanbeige | 0 | 0.80 | 1.90 |
| Greedy margin, MiniCPM5 | 0 | 0.50 | 1.10 |
| Gap lock | off | 3.0 | 4.5 |
| Router thresholds, shared / singleton | off | 0.035 / 0.055 | 0.10 / 0.12 |
| Qwen4 expert floor out of 8 | 8 | 6 | 4 |
| MiniCPM5 expert floor out of 16 | 16 | 12 | 10 |
| Unpruned leading / trailing layers | all | 3 / 2 | 2 / 1 |
| Qwen4 query-sparse top-k override | off | 512 | 256 |
| Static draft row cap | configured | configured | 24,576 |
| Nanbeige neural verification | standard | defer head to Loop 2 | defer head to Loop 2 |

The floor limits pruning. Qwen4 can keep shared experts above the floor. MiniCPM5 uses a fixed middle-layer budget across solo and multi-lane verification. This prevents another lane’s expert selection from changing the target at the same token. Qwen4 now respects the configured minimum during singleton pruning too. The old second pass could reduce it to three. MiniCPM5 uses the wider router policy for models selecting at least 16 experts. A four-expert trial produced broken prose, invalid JSON and garbled code on MiniCPM5. Keeping ten in turbo restored readable output. Nanbeige is dense and gets no MoE savings.

A first timed pass ordered 7 of 16 rows. MiniCPM5 fast changed from copying to discussing the edit on a warm repeat, falling to 117.8 tok/s against 241.8 strict. Nanbeige fast with the Loop 1 cascade reached 34.0 tok/s on prose against 41.0 strict. Qwen4 turbo with a 16,384-row cap reached 60.1 tok/s against 62.3 strict. The next pass tested fixed MiniCPM5 routing, deferred scoring in both Nanbeige tiers, a wider turbo draft shortlist and higher Qwen4 turbo pruning thresholds. Several changes ran together, so the comparison cannot isolate their individual effects.

The draft cap applies to supported static draft heads. Dynamic rows can extend the shortlist. Qwen4 already had a hot draft head. The target vocabulary stays intact. Deferred Nanbeige verification skips the first vocabulary pass, with a conditional second wave when the existing split-loop gate allows one. It keeps the second-loop KV updates on the committed path.

## Verification rules

* Standard requests prefill in strict mode. Approximate decode marks the KV boundary. Strict reuse and persistence stop at that boundary. The separate experimental turbo prefill opt-in was unset throughout.
* Eligible greedy requests can try an anchor and 15 suffix tokens. Existing depth, context, prompt, output budget and horizon gates still apply. Live SAM, workspace and suffix copies stop on their first mismatch. The last active prediction supplies the correction or bonus. History-only trees use exact edges. Qwen4 also disables relaxation for hybrid trees and prompt lookup. A match is relative to the current tier’s target.
* Neural trees take an exact child first. After rejection, both winner and candidate must permit a substitution. `TOKEN_LOCK_HARD` protects control tokens, digits, comparison and logic operators and control keywords. `TOKEN_LOCK_TIGHT` scales the margin to 0.35 for common punctuation, delimiters and identifiers. The top-two gap further reduces the margin. These checks govern substitutions, not changes from pruning.
* Sampled trees use full verified rows and the request sampler. Greedy margins do not apply. Strict sampling and the strict Qwen4 extent requirement stay unchanged. The greedy replay check below does not test the sampled distribution.
* With `OXE_SPEC_2BLOCK` unset, Qwen4 uses the same EcoSpec overlap and cost checks in all tiers outside adaptive horizon. It needs depth-seven survival at least 0.65, measured chain novelty below 0.90 and a predicted throughput gain. The automatic horizon requires an explicit opt-in for a second block. Setting the variable to 0 disables chaining.

## M4 Pro protocol

This preview uses the Apple M4 Pro with eight performance and four efficiency cores, 48 GiB and macOS 27.2.1 arm64. Build the Flash release server with `cargo build --locked --release -p server --features flash --bin oxe-server`. Use the [model files, arguments and prompts](V070-APPLE-M4-PRO-VS-LLAMACPP.json) for the three speculative servers and the [Wave 5 prefill settings](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md#reproduction). The models are MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16, and Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M.

Run one fresh server per model with a 16,384-token context, seven requested draft tokens, Metal auto, one sequence and prewarmed Qwen4 experts. POST nonstreaming chat completions over loopback at temperature zero with thinking disabled. Within each model run the base alias, then fast, then turbo. For each tier run the summary, prose, code, cold edit and warm edit. Append the 14,000-character summary for MiniCPM5. Use the same session for each edit pair, with caching requested only for the warm repeat. The other requests have no cached prompt tokens. The table reports one observation per cell. Order effects and changes in the generated text can affect rates. Small differences do not establish a speedup.

The [replay script](../../tools/lab/macos/tiers.py) uses the manifest’s loopback port and aliases. Start the corresponding speculative server and wait for prewarming. From the repository root, run the following for MiniCPM5, substituting `qwen` or `nano` and a new output path for the other models.

```sh
git show v0.5.18:crates/server/src/workspace_sam.rs > wave5-source.rs
python3 tools/lab/macos/tiers.py mini wave5-source.rs mini-results.json
```

## Quality checks

Separate HTTP processes ran all three tiers on each model. These are spot checks without a quality score.

* All nine responses matched the expected `get_weather` object when given an explicit JSON template with `arguments.city`, `days` and `metric` set to Oslo, 3 and true. With a natural-language description, all nine parsed and six matched. MiniCPM5 used `arguments.name` in all three tiers. No tool ran.
* All nine short Rust functions squared −3, 0 and 7 correctly after compilation. Nanbeige added Markdown fences in all three modes despite the raw-code instruction. The timed LRU prompt stops at 160 tokens. MiniCPM5 turbo invented a nonexistent Rust import, `std::marker::BuildStorage`. Do not treat these short completions as working implementations.
* Office-move plans covered phased migration and maintaining support. Some exceeded the requested word limit. Sampled autumn-leaf explanations at temperature 0.65 generally described chlorophyll loss, with some inaccurate details and extra commentary. For example, MiniCPM5 turbo incorrectly described chlorophyll as trapped by closing veins.
