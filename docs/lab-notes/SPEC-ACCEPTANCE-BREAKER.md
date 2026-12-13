# Strict speculative acceptance experiment

Base `519a7245ec431c1f1860fade7bbd57f290ab941e`. Enable with
`OXE_SPEC_HORIZON=1`. Keep the default off pending paired Snapdragon measurements.

## Proposal path

The strict tree drivers reserve room for a second neural pass if at least
12 lanes are available and survival through the first block reaches 0.55.
`OXE_SPEC_2BLOCK=0` still disables chaining. The selector expands the highest
surviving reachable edge first, breaking ties in insertion order. The first
child needs 0.32 cumulative survival and additional children need 0.15.
After three neural rounds with zero accepted drafts, the next three rounds
use cheap hints or plain decoding before the next neural probe.
One verify holds the anchor and at most 15 proposals. The extent planner uses
a static cost prior or a supplied profile in this mode.

Only a committed parent can teach a correction. Episodic memory dampens
losing siblings, including at a successful fork. It retains 64 recent failures
keyed by three preceding tokens and the failed successor. A verified reversal
or rewind can invalidate this evidence. WorkspaceSam filters up to 32 failed
edges per scope without appending rejected tokens. Both linear and tree
lookups stop at the first known failed edge, even inside a longer copy.
The server's direct DSpark and DFlash2 copy paths use the same 16-lane
limit and report failures before extending live history.

Qwen4 collects top-eight
expert IDs at layers 1, 3, 5 and 7 during dispatch. The request ledger requires
complete signatures. It compares the routes of the token before each
anchor because the anchor itself has yet to run at draft time. An open
correction can supply its committed prefix immediately. Its bonus stays
ineligible until it returns as an input.
These bounded hints can miss or evict earlier errors. They require no extra
target forward pass, but capture, lookup and the second draft have costs.

## Causal replay on x86_64

Run `cargo test --locked -p model --lib causal_corpus_replay -- --nocapture`.
The fixture scores 2,048 byte tokens per stream. Proposals copy up to three
earlier matching suffixes from the observed prefix. Match lengths determine
confidence. The edit starts with the first 2,048 bytes of `proposal_spans.rs`
and replays a rename of `token` to `target_id`. Other inputs are
`workspace_sam.rs`, `tests/fixtures/qwen36.json` and `README.md`.
The baseline uses the MiniCPM5 cost prior, its chaining gate and 2D subtree
selector. Both arms receive the same causal proposal source. Each round
includes one target bonus. Repeating the new arm reproduced all counts.

| Stream | Accepted/round before → after | Tokens/verify before → after | Verifies | Planned rows |
|---|---:|---:|---:|---:|
| Code | 0.3086 → 0.3221 | 1.3086 → 1.3221 | 1565 → 1549 | 2926 → 3105 |
| JSON | 0.6801 → 0.6996 | 1.6801 → 1.6996 | 1219 → 1205 | 3022 → 3208 |
| Prose | 0.2083 → 0.2220 | 1.2083 → 1.2220 | 1695 → 1676 | 2970 → 3149 |
| Edit | 10.9766 → 11.1905 | 11.9766 → 12.1905 | 171 → 168 | 2170 → 2166 |

These are selector measurements with a suffix-copy proxy. The cutoffs were
tuned on these inputs. Three streams spent more rows. No live throughput or
regression claim follows from the round counts. The 8–12 target remains
unproven for neural drafting on fresh text.

In `python3 -I tools/tsunami7/repair_replay.py`, combined suffix and route
matching recovered 2048, 1268 and 1065 of 2048 synthetic spans at 0%, 25%
and 50% route noise respectively. Suffix-only recovered 1026 in each case.
The harness supplies the synthetic signatures directly.

## Verification scope

The hardware available here is x86_64. The ARM tests use QEMU with
`-cpu max` and the AArch64 Rust target. Greedy tests compare target rows
with `f32::to_bits`. For nonzero temperature the requirement is equality of
the sampled distribution. A given seed need not consume the same random
draws under a different proposal.

* Synthetic MiniCPM5 with DSpark, eight prompt tokens and 24 output
  tokens including the prefill winner, matched the serial greedy sequence
  and every logit bit. With live SAM disabled the original arm accepted 0
  drafts in 3–4 speculative rounds plus 19–20 plain steps. Horizon accepted 5
  of 54 in 15 speculative rounds plus 3 plain steps on both runs.
  That is 0.333 accepted per speculative round and 1.333 tokens per
  speculative verify, up from 0 and 1. The baseline uses measured timing
  and its schedule may vary.
* The cached two-turn MiniCPM5 test matched serial tokens, logit bits
  and KV positions and repeated its counters (104 drafted, 4 accepted).
  The sampled HTTP test covered partial rewind, cancellation, stops and
  a 50,000-draw marginal check.
* In `strict_horizon_workspace_rejection`, a 32-lane MiniCPM5 engine
  received a stale 30-token workspace continuation. It drafted 15, accepted
  zero and matched the serial logit row bit for bit. Only the anchor entered
  live history. Both the episodic and workspace lookups suppressed the retry.
  The multi-turn filter test also starts a copy one token before the error.
* With distinct per-token routes, `predecessor_routes_retrieve_an_open_committed_span`
  retrieved all four committed successors and excluded the uncommitted fifth
  token. The earlier comparison paired different token positions.
* Nanbeige with DFlash2 exposed a seeded sampling difference when a
  single wave recycled predictions from siblings skipped by split verify.
  Strict horizon mode on looped models now feeds the same visited path
  to TokenRecycler and Ouroboros. The split versus single-wave test
  compares tokens, RNG state, KV position and logit bits at temperature
  0.8, alongside greedy parity.
* The ARM Flash suite exercised the Qwen4 C++ conditional head with one
  and eight threads, Rust tree walking, tap gathering, lane dropping,
  extent planning and route repair. The weights-backed route test uses
  synthetic MiniCPM5 at temperatures 0 and 0.8 and widths 1 through 16.
  This leaves full Qwen4 checkpoint inference and live router behavior
  unverified. The graph was cross-compiled with GCC 14 using ARMv8.6-A,
  FP16, dot product, i8mm and BF16 in place of the unsupported Oryon CPU
  flag. The cached ggml manifest identifies llama.cpp `7ac98f4a`.

## Checks

The initial targeted AArch64 runs passed 21 model and 13 Flash server tests.
The follow-up passed 13 Flash tests including the two new cases above,
plus three model tests covering DSpark rewind and Nanbeige split verify.
The host passed formatting, the SDK scan, environment documentation,
Flash test compilation and the server library suite (315 passed, 39
ignored). The combined host suite stopped in model tests (112 passed,
147 failed, 6 ignored). This build has stubs for AArch64 kernels.
The base commit reproduced the identical 147 failing test names
(108 passed, 6 ignored). Workspace Clippy with warnings denied reported
95 errors in `kernels-sys` and 101 in `oxn`, including the existing
`fetch_update` deprecations. The base commit reproduced the same error
messages and source locations. Neither crate changed.
