# Track 3B · Exact rejection witnesses and route-priced verification

Base `62292f7` (v0.6.0). Linux aarch64 on `air`, Apple M2, eight CPUs, 14 December 2026. Measurements below use synthetic data and native kernels. No model checkpoint or Snapdragon hardware was used.

## What changes

* `OXE_REJECT_WITNESS=on` probes exact packed target rows on strict greedy CPU verification with survival hints. The greedy scope in the Rust engine and the Qwen4 server's explicit per-call flag exclude sampled and full-logit verification. The probes use the final normalized activation, target activation quantizer and packed GEMV. MiniCPM5 and Nanbeige use the model engine, including Q8_0. Qwen4 uses the C++ Q4_K/Q6_K head.
* Each live parent gets at most four distinct eight-row groups. Children (including alternate draft choices) have priority, then the input anchor and remaining proposals. This uses the current tree and its verified anchor without a separate persistent history or another draft projection. A wide fork can exhaust the budget. Unprobed edges stay eligible.
* A finite higher logit, or an equal finite logit with a smaller vocabulary ID, eliminates the child. Traverse parents before children to eliminate the entire unreachable subtree. The root and every remaining possible winner still require an exhaustive target argmax. A missing witness never accepts a proposal. Dense GEMV slots map back to original tree indices. Interior holes return the existing invalid-token sentinel. The active count is the upper bound of the remaining lane IDs. With no cuts the existing two-wave policy still applies.
* `OXE_ROUTE_FOREST=on` reprices all active prefixes after routing, before expert work. Four 64-bit words account for up to 256 distinct experts per layer. For each possible retained width, divide summed cumulative survival (root mass 1) by estimated time. In units of one expert DDR transfer, time is two sets of root experts for fixed work, plus one unit per lane for compute, one per unique expert, and 16 more per nonresident Qwen4 expert. The 16× bandwidth ratio and fixed/compute costs are hypotheses. Invalid scores or out-of-range experts keep the width unchanged.
* The scheduler keeps at least two lanes when available. It compacts by shrinking the live prefix, with no copies or state renumbering. It can retain a wider prefix when a later candidate shares enough expert traffic to pay for preceding rows. It cannot remove an interior branch while retaining a later one during the trunk. Suspended suffixes stay suspended for that call. Every retained row keeps its full strict route. A cut can shorten a batch even when a suspended token would have matched. The target bonus starts the next step.
* Both controls default to `auto`, which retains v0.6.0 behavior like `off` until Snapdragon data supports changing the default. Qwen4 pricing respects the existing mid-verify drop gate.

## Correctness checks

The Rust mask differential covers two topologies, repeated tokens, EOS/EOG IDs, ties, one ULP either side, NaN, root and later misses, and all accepted. It compares the entire reachable walk and winner bits. A separate case exhausts the shortlist before the true winner. The 32-lane case checks mask capacity.

The synthetic MiniCPM5 and Nanbeige GGUF test forces a losing first child with a winning later sibling. It compares retained argmax and logit bits against fixed-tree verification, commits the same path, compares serialized state byte for byte, then checks continuation logits and state. The MoE case suspends a suffix before layer four. Full-logit and relaxed controls keep their rows.

Qwen4's packed Q6_K self-test compares original-index winners against exhaustive output for each possible missed edge in 6- and 12-row trees at 1 and 8 threads. The expert fixture checks 12- and 16-lane resident and partial-pool cases at 1, 4, 8 and 13 threads. The GDN slab test compares every retained width from 2 through T for T = 4, 8, 15 and 16, including internal and leaf state selection, against scalar per-node reference bytes. These are component tests. Full Qwen4 checkpoint generation and end-to-end cache replay remain unmeasured.

## Native head replay

Run `cargo run --release --locked -p kernels-sys --example forest_bench`. Rust 1.99.1, repository target flags, packed random weights with finite scales, K = 2048, eight independent activations, eight scoped CPU workers per sweep. Wall times include worker startup, packing the probe results and argmax reduction. Activation quantization and initial weight repacking are outside timing. Each value is the mean of five calls with rotated case order. Each retained winner and score is checked against the eight-lane sweep.

| Head | Baseline ms | First loss at positions 1 to 7, ms | All accepted ms |
|---|---:|---|---:|
| Q6_K 130560 | 8.803 | 5.872, 5.684, 7.262, 7.394, 7.740, 7.692, 8.802 | 9.259 |
| Q6_K 248320 | 16.496 | 11.396, 10.667, 13.762, 13.904, 14.420, 14.500, 16.549 | 16.562 |
| Q4_K 151936 | 8.352 | 4.068, 4.038, 5.332, 5.379, 6.792, 6.765, 8.368 | 8.411 |

The following mixes weight the all-accepted timing by 1 − r and the seven first-loss times equally by r/7. Flipping the low ID bit of an actual winner guarantees that the winner is in the probe group for these fixtures. This models **detectable** rejections. Real recall depends on the draft and vocabulary. The rates are synthetic.

| Head | 20% ms | 50% ms | 80% ms | Probe bytes at 20%, 50%, 80% |
|---|---:|---:|---:|---|
| Q6_K 130560 | 8.849 | 8.233 | 7.617 | 344064, 295680, 247296 |
| Q6_K 248320 | 15.969 | 15.081 | 14.192 | 344064, 295680, 247296 |
| Q4_K 151936 | 7.893 | 7.116 | 6.339 | 235930, 202752, 169574 |

**Weight traffic matters.** All eight lanes share one packed sweep. This benchmark saves zero full weight sweeps and adds the probe bytes above. One sweep reads 219340800, 417177600 or 175030272 weight bytes respectively. At 50% the arithmetic avoided corresponds to two lane-equivalents per batch, or 438385920, 834059520 and 349857792 logical weight bytes after probes. These figures count repeated operands and cannot be interpreted as DRAM savings. The smaller Q6_K case regressed at 20%.

## Route traffic replay

For 32 synthetic layers, start with 16 lanes, sample distinct experts uniformly within each lane and independently between lanes. Reprice surviving prefixes with survival 0.75 raised to lane index. Both runs finish at width 3 under pricing. Replay one native 512 × 2048 Q4_K GEMV per unique expert, 589824 bytes each, alternating baseline and priced order. This isolates resident weight traffic. It excludes per-token expert reuse compute, SSD, routing projections and the rest of the model. Simulate 10000 identical first-miss draws for the two widths with 75% conditional acceptance, counting the root. Divide mean committed tokens by the corresponding 32-layer weight footprint.

| Route | Fixed → priced expert reads | Reduction | Native replay ms | Simulated committed tokens/GiB | Ratio |
|---|---|---:|---|---|---:|
| 16/160 | 4165 → 1440 | 65.4% | 88.006 → 30.438 | 1.747 → 2.942 | 1.68× |
| 8/256 | 3238 → 744 | 77.0% | 69.142 → 15.827 | 2.248 → 5.695 | 2.53× |

## Snapdragon X projection

At an illustrative sustained 100 GB/s, eliminating one extra Q6_K weight sweep would save approximately 2.19 or 4.17 ms of bandwidth time. This requires a baseline that actually enters a second wave. The existing conditional head already skips it on early misses. In the resident replay, the same bandwidth assumption gives 16.07 and 14.71 ms less expert weight transfer per synthetic batch. These are transfer-only estimates. Real branch correlation, SSD hit rates, CPU utilization and shorter commits can change the outcome. Before promotion measure witness recall, full sweeps, expert misses, tokens per call and strict output/state parity on the same X1/X2 prompt traces.
