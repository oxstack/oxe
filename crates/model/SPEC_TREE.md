# Reusing a rejected proposal's siblings in strict decoding

The baseline at `2ef6c15` already has greedy tree search, depth-based RoPE,
ancestor masks and path commits. Its DSpark temperature sampler stops at
the first rejected draft. The new `DsparkDriver::step_sampled` takes one
tree forward when strict, tree-enabled, Top64, pure-attention, aligned and
within budget. A residual draw that lands on a sibling keeps using the
batch. Greedy and other fallback paths retain their existing dispatch.
The server has a separate sampler. Its integration is described below.

## Why the walk is exact

For a fixed reached history let p be the normalized target after all
applicable sampling transforms. First consider a proposal X drawn from q.
Accept X with probability min(1, p(X)/q(X)). The unconditional mass
accepted at token t is min(p(t),q(t)). The total rejection probability is

    R = 1 - sum_t min(p(t),q(t)) = sum_t max(p(t)-q(t),0).

On rejection sample from max(p-q,0)/R. Adding the two contributions at
each t gives p(t), including when q(t)=0. When R=0 the rejection branch
is unreachable. A deterministic child x has q = delta_x, hence acceptance
p(x) and residual p conditioned on excluding x. A leaf draws directly
from p. The implementation accepts unnormalized target weights, accumulates
in f64 and sums positive residuals directly. The proof is in real arithmetic.
Finite RNG precision and floating-point rounding apply as in ordinary sampling.

The child lookup happens **after** this draw. A matching child has exactly
the emitted history. A miss is the bonus and ends the walk. Induction over
histories gives the target sequence law. Use fresh independent randomness
at each reached node. With stochastic proposals q must describe the actual
conditional draw given selection and history. A sampled candidate selected
by reranking several draws generally has a different law. The driver uses
point proposals throughout. For seed parity with ordinary sampling, call
the identical target sampler once per reached row instead. Rejection sampling
preserves the law and can consume a different number of uniforms.

For greedy, pass the strict target argmax for each lane to `walk`. No score
can change the winner. For parent u of v, depth(v)=depth(u)+1 and
mask(v)=mask(u) OR (1 << v), initialized at depth 0 and mask 1.
`engine::fattn::TreeSpec` applies RoPE at base + depth and exposes only the
prefix and these ancestors in causal order. Thus the per-lane inputs and
arithmetic match the serial path. For accepted lane indices L, L[0]=0
and L[i] >= i with strict increase. Forward copying row L[i] to i cannot
overwrite a later source. `Engine::commit_tree` also clears rejected V
slots. The Qwen4 graph owns QSA compaction, conv windows and two-bank GDN
replay through `GraphCtx::commit_tree`. Use its rewind for a shorter path.
Never flatten a recurrent tree into a linear commit.

For a fixed candidate trie and deterministic proposals let s(v) be the
probability of reaching prefix v. The accepted count is the sum of the
indicators for all visited non-root nodes. Its expectation is sum s(v),
plus one for output including the bonus. Since each child has mass at most
its parent's, descending mass with topological tie breaking is prefix
closed. The first B entries maximize the sum for a fixed B-lane budget
among the eligible nodes. High conditional entropy spreads mass over
siblings naturally. Draft estimates affect efficiency only. With estimates
the optimum concerns the scores, and a variable MoE cost can favor a
smaller plan. Keep the existing cost model when choosing B. Packing and
walking use fixed arrays, with at most 32 inputs and 16 lanes. The native
temperature sampler reuses one f32 vocabulary row per step. No new model
weights or recurrent snapshots are required.

## Replay on held-out code

Run from the repository root with gzip available.

```sh
CARGO_PROFILE_TEST_DEBUG=0 cargo test --locked -p model --lib spec_tree -- --include-ignored --nocapture
```

The test tokenizes `crates/model/src/engine.rs` at `2ef6c15` with the
Qwen3.6 fixture (171,637 BPE tokens). Index only the first three quarters.
At each of 42,895 held-out anchors take the longest suffix of 1–6 tokens
with at least two indexed occurrences and the last 32 such continuations
at most. Missing history yields only the root. Mean empirical next-token
entropy across anchors was 1.46569 bits. Prefix frequency estimates joint
mass. Compare the chain maximizing summed prefix counts over all training
continuations with a tree of up to 16 lanes including the anchor. Both
predict the same held-out stream. The simulation uses code history as a
draft proxy and the actual next tokens as the target oracle. It measures
neither neural model's logits or on-device throughput.

| Depth cap | Expected accepted under history, chain → tree | Held-out accepted per anchor | Gain | Serial replay passes | Total verified rows |
|---|---|---|---|---|---|
| 7 | 2.448 → 3.865 | 0.830 → 1.336 | +61.0% | 28,030 → 23,166 | 209,225 → 330,719 |
| 15 | 4.209 → 4.456 | 0.990 → 1.358 | +37.2% | 27,810 → 23,422 | 412,995 → 343,012 |

Accepted counts exclude the bonus. Serial replay advances by accepted + 1
from each method's own successive positions until covering the evaluation
window. Each pass reads the shared weights once under a streaming model.
That component falls by 17.35% and 15.78% respectively. At depth 7 the
tree processes 58.1% more rows, so extra experts and KV traffic matter.
At depth 15 it processes 16.9% fewer. For mean pass cost ratio r, elapsed
time ratio is r times tree passes / chain passes. Break-even r is 1.210
and 1.187. Assuming r=1.05 gives 13.2% and 11.6% less time respectively.
These are sensitivity calculations. A width-16 versus width-1 kernel
ratio alone does not establish r for either workload.

On an x86-64 i9-9880H, median pack + walk took 344 ns and 411 ns respectively
(nine runs of 32 repetitions over the first 4,096 anchors, test opt-level 2).
This excludes drafting, target compute, sampling and commit. For a hardware comparison,
measure those phases, expert bytes and end-to-end tokens/s
on each Snapdragon SKU with the same model, cache state and prompts.

## Sampled DSpark over HTTP

With `--mtp-sampled` enabled, strict requests at positive temperature can
use up to 16 lanes. The ordinary worker and the continuous scheduler with
one active slot both call `Engine::decode_sampled_tree`. Independent
concurrent MiniCPM slots retain their packed multi-slot verifier. A slot
can return to tree decoding once it owns the primary KV again.

DSpark chooses the topology and calls the server sampler only on reached
lanes. With a fixed seed each row uses the serial draw, so the token stream
is reproducible with speculation disabled. With a random seed, a point
proposal uses Leviathan acceptance and residual resampling on the same
filtered weights. Both count previous draws while walking, then undo
those temporary counts so the streaming loop can apply penalties one
token at a time. Only tracing and logprobs require copies of path logits.

The bonus has a row but no KV. For a path of length m, the worker holds
m-1 queued entries and the scheduler drains the same burst before admitting
peers. Stopping after consuming i drafts rewinds to the anchor plus i.
Schema-constrained requests, forced thinking budgets and greedy sampling
keep their existing dispatch. Unsupported trees return before any draw.

### Snapdragon comparison

Use a matched MiniCPM5 target and DSpark GGUF. In one terminal run

```sh
cargo run --locked --release -p server --bin oxe-server -- \
  --model "$TARGET" --draft-model "$DSPARK" --spec-type draft-dspark \
  --spec-draft-n-max 7 --mtp-sampled --ctx-size 8192 --port 8080
```

In another terminal compare strict, uncached requests at the same seed

```sh
for spec in false true; do
  curl -fsS http://127.0.0.1:8080/completion -H 'Content-Type: application/json' \
    -d '{"prompt":"Write a Rust merge sort with unit tests.\n","temperature":0.8,"seed":42,"n_predict":256,"cache_prompt":false,"return_tokens":true,"speculative":'"${spec}"'}' \
    > "sample-$spec.json"
  jq '.timings | {mode, predicted_n, predicted_per_second, draft_n, draft_n_accepted}' "sample-$spec.json"
done
jq -es '.[0].tokens == .[1].tokens and (.[1].timings.draft_n > 0)' sample-false.json sample-true.json
```

### Qwen4 shared QSA scoring

`fg_qsa_select_op` shares the Rust scan's tile widening and scoring for
two or more active queries over contiguous completed pools. Each worker
processes its own key range. A nonzero mask or a discontinuous pool ends
the range. The graph retains the existing suffix scores, virtual tree
pools, top-k merge and emission. Different slots' private KV never enter
the common scan. The graph already shared key accesses on some paths, so
the standalone scan's traffic ratio does not predict the HTTP speedup.

### Separate Qwen4 DFlash2 sampling design

In Qwen4 `run_dflash2_cycle`, keep the cost-selected topology. Import
`Tree::from_graph(vslice, pslice)` **before** verification and fall back
before mutation on unsupported widths or invalid inputs. Request full
logits and retain the existing single `verify_tree` or linear `verify`.
Replace the full-logit greedy walk for eligible sampled calls with

```rust
let result = tree.walk_active(na, |lane, draft| {
    let start = lane * n_vocab;
    choose(lane, &self.spec_lbuf[start..start + n_vocab], draft)
});
let commit_m = result.lanes().len();
for (dst, &lane) in path.iter_mut().zip(result.lanes()) {
    *dst = lane as i32; // lane < 16
}
argmaxes.extend_from_slice(result.output());
```

Here na is the actual active prefix from the graph. Preserve the existing
branch on is_tree, path commit, spec_win, path-indexed logits, taps,
history and rewind. Export the chosen vector before any bonus removal.
Exclude sampled matches from greedy confidence calibration.

## Verification scope

The ARM64 model tests under QEMU exercised synthetic MiniCPM5, all 16 lane
logits by bit pattern, a noncontiguous path, rewind, subsequent serial
decode and DSpark feature/SAM alignment. The existing F16/KV8 tree and
12/16-lane tests also cover the backend. The GDN portion of the existing
`fg_selftest_tree` was compiled separately with its NEON kernels and run
under QEMU (8/16 lanes, drop and replay). The production ggml archives
needed for a full Qwen4 graph run were unavailable.

The server's `sampled_tree` tests exercise the HTTP handler,
worker rewind, seeded logprob parity, and marginal frequencies.
Under ARM64 QEMU a standalone harness also compared the graph's QSA
selector against independent scoring with FP16-FML and F32 queries.
Scores and selected token IDs matched for 1 and 3 workers across
1, 2, 7, 16, 25 and 37 queries. No live Snapdragon benchmark is claimed.
