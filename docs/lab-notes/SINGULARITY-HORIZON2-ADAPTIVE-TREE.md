# Horizon 2.0 adaptive tree fusion

This experiment changes strict greedy proposals on a single slot. Use
`OXE_SPEC_TREE=on` with tree drafting enabled. `auto` follows Horizon and
`off` remains the default. For episodic proposals outside Horizon, also set
`OXE_EPISODIC_DRAFT=on`. No new environment variables are required.

## Which rows get verified

DSpark and DFlash2 keep their pure-attention gate. Qwen4 DFlash2 requires
argmax, no extent or triple, and no confidence override. The existing guard
can still choose calibration or cooldown. Direct live copies can still bypass
neural drafting. On eligible Qwen4 hybrid steps the workspace query moves
from the copy bypass to the neural merge so a workspace match can compete
with the drafter. The request scope still controls access to the workspace.

The 32-entry candidate array has room for 14 neural nodes including the
anchor, a 15-token workspace continuation and three episodic additions.
Record each parent's best neural child before hint boosts. For this path
episodic evidence enters through the tree merge instead of biasing the
original neural logits. Merge identical edges and retain the descendants
of competing edges. Live SAM, recycling, repair and optional second-block
drafts share remaining capacity. A seven-slot neural model alone cannot
supply 15 drafts. Two seven-slot blocks reach 14, while historical chains
can reach 15. Existing second-block gates still apply.

Selection adds at most 15 rows to the anchor and honors narrower caller
budgets. One target verify handles the selected tree. Verify cost can
increase with width and expert traffic. The target's causal mask, argmax
walk, lane dropping and KV commit are unchanged. A matching child continues
the walk, including on a non-primary branch. A miss emits the target's
correction. Only the visited input lanes become live KV. Sampled proposals
and relaxed acceptance use their existing paths.

## Controller and expected value

Each request starts with acceptance A = 0.25 and fork-hit rate H = 0.
After a fused walk, update A with accepted draft count divided by maximum
planned depth. Update H once per visited fork with 1 for a later child
and 0 for the first child or a correction. Both EWMAs use a new-observation
weight of 0.25. The server resets them at request scope changes, including
ephemeral requests.

For child depths 1–3 the sibling ratio floor is
`clamp(0.45 + 0.53 A² − 0.50 H, 0.45, 0.98)`. Later depths use at least
0.80. Allow three children early when the floor is at most 0.75 or the
third edge has independent support. Otherwise allow two. Neural winners,
workspace matches of at least four tokens and episodic additions or boosts
bypass the ratio test. They still compete for rows on expected value.

Let s be the merged joint score and p the parent of i. Use
`q(i|p) = s(i) / max(s(p), sum of positive child scores)`.
Any missing mass represents an unproposed winner. Long copies are correlated.
For workspace matches of at least eight tokens, mix q with a uniform
distribution on the supported long-copy children of p using weight
`min(A, 0.95)`. This leaves some probability for disagreements even after
a perfect streak. Rejected edges with zero mass stay excluded.

Starting with P(root) = 1, propagate `P(i) = P(p) q(i|p)`. Each accepted
draft contributes its path indicator, so expected accepted drafts are
`sum P(i)` over selected non-root nodes. Including the target bonus gives
`E = 1 + sum P(i)`. For a frontier node, compare `(E + P(i)) / V(M+1,S')`
with `E / V(M,S)`, where M is width, S counts extra siblings and V is
the driver's fixed verify-time prior. For Eₓ experts with K active, price
`V = fixed + per_row × (M−1) + per_expert × Eₓ × (1 − (1 − K/Eₓ)^(M−0.35 S))`.
Dense targets omit the expert term. Choose the eligible node with
the largest strictly improving rate. Stop if none improves it. With a flat
tile each positive path mass improves the rate. The expectation is exact
under this proposal model. The probabilities and costs are estimates, and
the greedy search makes no global optimality guarantee.

## Replay

Run `cargo test -p model --lib adaptive_fusion_replay -- --nocapture`.
Each stream contains 2,048 byte tokens. Cold prose uses README.md and Rust
uses workspace_sam.rs. The edit replaces token with target_id in
proposal_spans.rs and primes a suffix automaton with the original revision.
A two-byte suffix proxy copies up to seven bytes from prior output, with
up to five bytes from a different match as runner-up. The history source
uses the real suffix automaton and the workspace merge API. No future
output is searched. Two synthetic streams use the same repeating eight-byte
records with a variable third byte. One supplies a runner-up at 0.39 versus
0.60, the other supplies a competing eight-token-match history hint.

Linear uses only the primary chain. Binary uses the old 0.80 rule with
the same hints as adaptive. Flat prices one verify equally for every width.
Priced uses the untrained MiniCPM5 MoE cost prior. Rows include anchors.
Accepted excludes the bonus, so accepted per verify is exactly accepted
divided by steps. Add one for emitted tokens per verify. Savings are relative
to linear and binary respectively.

| Stream | Policy | Steps | Accepted | Accepted/verify | Rows | Steps saved vs linear / binary |
|---|---|---:|---:|---:|---:|---:|
| prose | linear | 1526 | 522 | 0.3421 | 7923 | — |
| prose | binary | 1505 | 543 | 0.3608 | 8340 | — |
| prose | flat | 1433 | 615 | 0.4292 | 10156 | 93 / 72 |
| prose | priced | 1445 | 603 | 0.4173 | 9824 | 81 / 60 |
| rust | linear | 1408 | 640 | 0.4545 | 7065 | — |
| rust | binary | 1367 | 681 | 0.4982 | 7402 | — |
| rust | flat | 1312 | 736 | 0.5610 | 8795 | 96 / 55 |
| rust | priced | 1317 | 731 | 0.5550 | 8441 | 91 / 50 |
| edit | linear | 1098 | 950 | 0.8652 | 5274 | — |
| edit | binary | 165 | 1883 | 11.4121 | 2368 | — |
| edit | flat | 152 | 1896 | 12.4737 | 2220 | 946 / 13 |
| edit | priced | 157 | 1891 | 12.0446 | 2187 | 941 / 8 |
| fork | linear | 426 | 1622 | 3.8075 | 2898 | — |
| fork | binary | 426 | 1622 | 3.8075 | 2898 | — |
| fork | flat | 297 | 1751 | 5.8956 | 3323 | 129 / 129 |
| fork | priced | 297 | 1751 | 5.8956 | 3323 | 129 / 129 |
| disagree | linear | 426 | 1622 | 3.8075 | 2898 | — |
| disagree | binary | 342 | 1706 | 4.9883 | 2478 | — |
| disagree | flat | 257 | 1791 | 6.9689 | 3328 | 169 / 85 |
| disagree | priced | 342 | 1706 | 4.9883 | 2477 | 84 / 0 |

The flat scenario saves 13 verifies and 148 rows on the edit versus binary.
On cold prose it saves 72 verifies but adds 1,816 rows. With the MoE prior,
the disagreement case ties binary on steps. These are scheduler replays.
They do not time the drafter, account for guard cooldown or prove faster
decode on Snapdragon X. The priced variant uses the same hardware prior
as the drivers. Using fitted wall-clock coefficients instead caused
non-repeatable schedules under emulation, so timing observations are
excluded from this selector.

## Paired mini-model check

One ARM64 QEMU run of `horizon_paired_mini` used the synthetic three-layer
MiniCPM5 fixture, DSpark Q8_0 Top64, an eight-token prompt and 24 outputs.
With `OXE_SPEC_TREE=auto`, the two Horizon passes each used 10 steps,
60 drafts and 14 accepted drafts (1.40 accepted per step). The two passes
with Horizon disabled each used 17 steps and accepted 7 drafts (0.412 per
step), with 36 and 35 drafts respectively. This compares the entire Horizon
policy, including its guard and episodic setting. The emulated runs were
slower with Horizon enabled (16.5–17.7 versus 25.5–25.8 tokens/s). CPU
emulation timing does not estimate Snapdragon throughput. The mini-model
result demonstrates why fewer verifies alone cannot establish a speedup.

## Correctness and reproducibility

- `adaptive_scalar_parity` exercises the production tree mask and graph
  walk against a scalar reference on x86_64 and ARM64. It covers 16 widths,
  three branching factors and 17 seeds. It compares float bits, the
  gathered prefix and the following prediction. The reference has its own
  scalar attention and KV representation.
- `horizon_binary_0ulp_walk_and_committed_kv` uses a six-layer synthetic
  MiniCPM5 MoE with both default F16 and KV8. The serial oracle saves each
  greedy prefix and replays divergent suffixes. The test compares every
  lane's logits bitwise, causal masks, output tokens, position, serialized
  live KV, next greedy token, next logits and live KV after that step.
  All 136 cases passed under ARM64 QEMU. They include M = 1–16, depth 1–15,
  binary and ternary forks at every feasible width, correction,
  and separate neural, workspace and episodic winners. The historical
  cases exercise the workspace merge with supplied token sequences and
  the real episodic rejection-memory injector. This matrix samples
  topologies and does not enumerate every possible parent vector.
- `horizon_workspace_continues_after_neural_disagreement` checks a real
  scoped WorkspaceSAM query, isolation from a second scope and the complete
  target walk down either side of a depth-two disagreement.
- The DSpark episodic and tree rewind tests and the synthetic Nanbeige
  DFlash2 test compare driver outputs with plain decoding. The server's
  `horizon_paired_mini` also exercises automatic activation. Use an isolated
  temporary directory with a clean parent so draft auto-discovery cannot
  pick up another test's GGUF.

With the repository's ARM cross compiler and QEMU user-mode runner configured,
the focused commands are

```sh
cargo test --target aarch64-unknown-linux-gnu -p model --lib horizon
OXE_SPEC_TREE=on OXE_EPISODIC_DRAFT=on cargo test --target aarch64-unknown-linux-gnu -p model --lib -- \
  dspark_episodic_strict_0ulp_parity_and_rewind dspark_tree_lossless_parity_vs_plain_and_rewind \
  nanbeige_dflash2_synthetic_bit_exact_parity_and_discovery
OXE_SPEC_TREE=auto cargo test --target aarch64-unknown-linux-gnu -p server --lib horizon_paired_mini
```

The ARM64 tests run production kernels under emulation. The Qwen4 flash
feature was cross-checked at build time. No live Qwen4 weights or physical
Snapdragon benchmarks were used. The native x86_64 build substitutes
panicking stubs for the ARM kernels. A native comparison using
`CARGO_PROFILE_TEST_OPT_LEVEL=0` found the same 149 failing model unit
tests and 21 failing model integration tests as base commit
`0bc20f07aa6942ae6d8ca92c5f3472ec1f9d1f2e`. All four new portable model
tests and the server workspace test passed. Native production-kernel parity remains unverified.
