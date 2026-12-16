# Wave 2C on Snapdragon X Plus

This development run compares request-level plain decoding with native MTP and scoped copies in the same CPU server. It tests the combined policy. It cannot attribute a speed change to an individual proposer or establish performance on another host.

## Method

- Snapdragon X Plus, eight CPU cores, 30.7 GiB usable RAM. Qwen4-35B-A3B UD-IQ3_S, built-in block 40, maximum neural depth four, 1,024-token context, strict mode. No external draft weights or NPU. Loopback port 18264 in a separate user unit with swap disabled.
- Three trials per condition, 16 output tokens per request with EOS ignored. Plain sets `speculative=false`. The order was plain first, speculative first, plain first. Each arm and trial used a separate session. One process served all requests. The first plain request overlapped expert prewarming and is included. Other build activity on the host may affect these short runs. Cold means prompt reuse disabled. Session parking, echo and disk state were off.
- Each trial began with a Rust validation function ending in `if user`. The warm edit added `.is_empty() {`. The rename changed `user` to `account`. The next request included the renamed completion and asked for an admin validator. Sampling used a separate vector deduplication prompt with temperature 0.6, top-k 40, top-p 0.95, min-p 0 and seeds 1234–1236.
- The client checked token counts and compared SHA-256 digests of JSON token-ID arrays. The [sanitized data](V090-WAVE2C-UNLEASHED-SAM-AND-SAMPLED-MTP.json) contains response timings and digests. It omits prompts, generated text, credentials and session names. Wall time includes the HTTP round trip and prefill. Decode rates come from the server's predicted-token timing.

## Results

All **12 of 12 greedy pairs matched** (192 generated token IDs in each arm). At T=0.6 speculative decode was **9.5% slower** despite accepting 25 of 31 drafted tokens. The sampled comparison tests throughput. Different random-number consumption makes equal-seed transcript equality unsuitable for verifying the distribution.

| Workload | Input / cached tokens | Plain tok/s | Spec tok/s | Change | Plain / spec wall ms | Accepted / drafted |
|---|---:|---:|---:|---:|---:|---:|
| Cold coding | 35 / 0 | 20.84 | 29.07 | +39.5% | 1531 / 1396 | 24 / 27 |
| Warm edit | 39 / 35 | 21.29 | 25.92 | +21.8% | 849 / 719 | 37 / 40 |
| Renamed identifier | 35 / 0 | 21.49 | 28.22 | +31.3% | 1337 / 1164 | 29 / 33 |
| Cross-request continuation | 81 / 50 | 18.50 | 23.22 | +25.5% | 1618 / 1439 | 31 / 33 |
| Sampled coding | 32 / 0 | 19.74 | 17.87 | −9.5% | 1662 / 1708 | 25 / 31 |

Rates and times are three-run medians. Acceptance counts are totals. These short prompts do not measure the maximum copy width or sustained long-context throughput.

## Memory and isolation

The unit had a 15 GiB memory limit and `MemorySwapMax=0`. An initial IQ3_S run sized its expert cache at 13.38 GiB from host memory and hit the unit's OOM limit after 12 requests. A separate IQ2_M timing attempt overlapped heavy compilation. Both attempts are excluded.

For the completed run, a private mount namespace exposed a snapshot of `/proc/meminfo` with `MemAvailable` capped at 9 GiB for cache sizing. This produced an 8.56 GiB CPU expert cache with at least 133 of 256 experts per layer. The binary used four requested decode and batch threads and the existing IQ3_S sidecar. This run does not validate default memory sizing.

The kernel reported **11.66 GiB cgroup peak**, **11.53 GiB process VmHWM** and **0 B cgroup swap peak**. After three seconds of settling, the server accumulated zero user or system ticks over ten seconds (0.00% at that resolution). The host already used swap and host-wide usage rose during the work. The zero-swap result applies only to the benchmark unit.

## What the tests cover

The native selector compares expected tokens per millisecond across feasible copy widths and MTP depths, including an estimate of deferred hidden-state catch-up. Both SAMs receive evidence until the first mismatch or the end of observed output. Long workspace copies can grow from 4 through 8 and 16 to 24 proposals, subject to graph, expert and context limits. Sampled verification retains the 16-lane mask. Greedy two- and four-token probes contribute the first novel edge to the native sibling ranking.

The slot index uses the scoped token ring. It supports conservative ASCII piece bindings and verified bare/space variants. An unknown binding stops the continuation. The synthetic rename test exercises the slot mapping directly. A renamed HTTP prompt alone does not establish a slot hit.

For sampled native MTP the head exposes up to eight masses. Rust temperature-scales and normalizes that support, draws from it and passes the same law to Leviathan. The target still uses the request sampler. A stochastic parent has one proposal. Width uses prior draws and the current law's collision probability before drawing. SAM remains deterministic. Grammar-constrained requests retain the existing fallback.

The exact test enumerates a dyadic law with target-only support. The seeded tests check empirical total variation and overlap acceptance across 60,000 seeds per case, including a 41-token target and disjoint support. Finite samples cannot establish zero total variation for every distribution.
