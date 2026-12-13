# Strict speculative acceptance experiment

Base `519a7245ec431c1f1860fade7bbd57f290ab941e`. Enable with
`OXE_SPEC_HORIZON=1`. See [paired X Plus measurements](X-PLUS-WAVE5-SPEC-LIVE.md) for the subsequent server auto policy.

## Proposal path

The strict tree drivers reserve room for a second neural pass if at least
12 lanes are available and survival through the first block reaches 0.55.
`OXE_SPEC_2BLOCK=0` still disables chaining. The selector expands the highest
surviving reachable edge first, breaking ties in insertion order. The first
child needs 0.32 cumulative survival and additional children need 0.15.
After three neural rounds with zero accepted drafts, the next three rounds
use cheap hints or plain decoding before the next neural probe.
A second pass that matches a hint follows the existing prefix before
adding new nodes. In the overlap test the selected depth rises from 8
to 14, preserving a sibling in lane 16. Filtered edges remain closed.
The DSpark linear fallback also uses token-based cooldown and filters
both copied and neural proposals. Explicit pass flags control
hidden-state attribution independently of elapsed time.
One verify holds the anchor and at most 15 proposals. The extent planner uses
a static cost prior or a supplied profile in this mode.

Only a committed parent can teach a correction. Episodic memory dampens
losing siblings, including at a successful fork. It retains 64 recent failures
keyed by three preceding tokens and the failed successor. A verified reversal
or rewind can invalidate this evidence. For live copies, compare six tokens
when available to distinguish similar contexts. Once the correct successor
returns as a committed input, a matching copy may splice in the committed
suffix from that offset. The splice stays within the original length and
checks every further edge. Rewinds discard the offsets.

If exact live SAM lookup misses, a period of one to eight tokens repeated
at least three times across at least six tokens can supply up to 15
proposals. The anchor participates in the match. A stored continuation
takes priority because periodic extrapolation can displace an exact edit.
WorkspaceSam filters up to 32 failed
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

### Tokenized replay

With `OXE_TEST_MODEL` set to the Unsloth Qwen3-0.6B GGUF (SHA-256
`1c15a88244c9e852516e5ba0e394fc97f2182f1f2757413fb99fe6a9214c033b`),
run `cargo test --locked -p model --lib tokenized_corpus_replay -- --ignored --nocapture`.
This uses the tokenizer only, with special tokens disabled. The same
source files are cut at 2,048 token IDs, so the spans are longer than
in the byte test. Both runs of the new arm produced identical counts.

| Stream | Accepted/round before → after | Tokens/verify before → after | Verifies | Planned rows |
|---|---:|---:|---:|---:|
| Code | 0.1454 → 0.1467 | 1.1454 → 1.1467 | 1788 → 1786 | 2424 → 2496 |
| JSON | 0.5422 → 0.5742 | 1.5422 → 1.5742 | 1328 → 1301 | 3254 → 3470 |
| Prose | 0.1106 → 0.1167 | 1.1106 → 1.1167 | 1844 → 1834 | 2430 → 2500 |
| Edit | 5.6928 → 5.8267 | 6.6928 → 6.8267 | 306 → 300 | 2365 → 2422 |

In aggregate the proxy saved 45 verifies and spent 415 more rows.
Even edit replay falls short of eight accepted tokens with this tokenizer.

### Direct copy in isolation

The same tests separately exercise the production live SAM lookup, periodic
fallback and episodic copy filter. Misses take a plain step. Each stream
supplies the target tokens only after drafting, with no neural proposals,
workspace hints or lane dropping. The table uses Qwen3 token IDs.

| Stream | Accepted/step before → after | Tokens/step before → after | Steps | Planned rows |
|---|---:|---:|---:|---:|
| Code | 0.0650 → 0.0656 | 1.0650 → 1.0656 | 1923 → 1922 | 2455 → 2421 |
| JSON | 0.3281 → 0.3333 | 1.3281 → 1.3333 | 1542 → 1536 | 3728 → 3371 |
| Prose | 0.0438 → 0.0449 | 1.0438 → 1.0449 | 1962 → 1960 | 2498 → 2522 |
| Edit | 5.1687 → 5.1502 | 6.1687 → 6.1502 | 332 → 333 | 2326 → 2343 |

Across these inputs the copy arm saved eight steps and 350 planned rows.
Edit regressed by one step. On byte inputs code and edit tied, JSON saved
four steps and prose took three more. The byte edit needed 187 steps
when periodic proposals took priority and 171 after restoring SAM priority.

### Direct-copy ablation

Run `cargo test --locked -p model --lib tokenized_copy_ablation -- --ignored --nocapture`
with the same tokenizer. On the original edit, periodic fallback alone
matched baseline at 332 steps. Repair alone and both features took 333.
Four additional 2,048-token windows gave the following results. Every
configuration repeated its counts exactly.

| Input | Steps (baseline / periodic / repair / both) | Accepted/step baseline → both | Tokens/step baseline → both | Rows baseline → both |
|---|---:|---:|---:|---:|
| Code, `generate.rs` | 1975 / 1975 / 1973 / 1973 | 0.0370 → 0.0380 | 1.0370 → 1.0380 | 2479 → 2447 |
| JSON, `ornith.json` | 1521 / 1519 / 1519 / 1517 | 0.3465 → 0.3500 | 1.3465 → 1.3500 | 3672 → 3373 |
| Prose, next README window | 1864 / 1862 / 1867 / 1865 | 0.0987 → 0.0981 | 1.0987 → 1.0981 | 3569 → 3482 |
| Edit, `extent_tree.rs` rename | 155 / 155 / 155 / 155 | 12.2129 → 12.2129 | 13.2129 → 13.2129 | 2063 → 2063 |

The combined arm saved five steps and 418 rows overall. Repair cost
three steps on prose, two of which periodic fallback recovered. The
second edit already exceeded 12 accepted per step at baseline.

### Route replay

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

## Paired production decode

On AArch64, set `OXE_TEST_MODEL` and `OXE_TEST_DRAFT` to a matching pair.
Use the corresponding test with the default strict settings.

```sh
cargo test --release --locked -p server --lib horizon_paired_minicpm5 -- --ignored --nocapture
cargo test --release --locked -p server --features flash --lib horizon_paired_qwen4 -- --ignored --nocapture
```

The two tests run code, JSON, prose and edit prompts at fixed length
(96 decode positions beyond the prefill winner, ignoring EOS). They
compare both arms to serial target logits bitwise, then time greedy
argmax in baseline, horizon, horizon, baseline order. Each pair shares
a resident engine with sequence resets. Time excludes prompt prefill.
Steps include plain fallbacks. A truncated final step charges its whole
draft cost and counts only the retained rows before the bonus as accepted.
The two horizon runs must reproduce every step's draft and acceptance counts.

The same harness ran on synthetic MiniCPM5 and DSpark under QEMU
with one thread, eight prompt tokens, 24 decode positions and SAM on.
Both arms matched every serial logit bit. The output contains repetitions
and cannot represent fresh text.

| Run | Steps | Drafted | Accepted | Accepted/step | Tokens/step | Emulated tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1 | 18 | 39 | 6 | 0.3333 | 1.3333 | 22.742 |
| Horizon 1 | 10 | 60 | 14 | 1.4000 | 2.4000 | 6.993 |
| Horizon 2 | 10 | 60 | 14 | 1.4000 | 2.4000 | 9.325 |
| Baseline 2 | 18 | 33 | 6 | 0.3333 | 1.3333 | 8.051 |

Before adding the periodic fallback, both horizon passes used 12 steps,
drafted 56 and accepted 12. The final schedule saved two further steps.
The horizon pair took longer in aggregate than baseline. Other builds
and tests shared the host and the baseline varied substantially. These
times cannot establish Snapdragon throughput or absence of regressions.

## Checks

The final targeted AArch64 run passed 18 model and 15 Flash server tests.
The weights-dependent paired tests remain unrun. The host passed all 17
focused replay and episodic tests, including the GGUF tokenizer replay.
It also passed formatting, the SDK scan, environment documentation,
Flash test compilation and the server library suite (315 passed, 39
ignored). The combined host suite stopped in model tests (115 passed,
147 failed, 7 ignored). This build has stubs for AArch64 kernels.
The base commit reproduced the identical 147 failing test names
(108 passed, 6 ignored). Workspace Clippy with warnings denied reported
95 errors in `kernels-sys` and 101 in `oxn`, including the existing
`fetch_update` deprecations. The base commit reproduced the same error
messages and source locations. Neither crate changed.
