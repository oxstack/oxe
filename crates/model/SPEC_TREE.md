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
This excludes drafting, target compute, sampling and commit. Before enabling
server dispatch, measure those phases, expert bytes and end-to-end tokens/s
on each Snapdragon SKU with the same model, cache state and prompts.

## Server wiring after the parallel changes land

1. Add an object-safe optional method next to `Engine::decode_spec_probs`
   with a default `Ok(None)`. Accept the anchor and
   `&mut dyn FnMut(usize, &[f32], Option<u32>) -> u32`. Return
   `Result<Option<(Vec<u32>, Vec<Vec<f32>>)>>` with **all** chosen outputs
   including the bonus and their corresponding verified rows in path order.
   None must leave state and RNG untouched. Respect existing depth, strict
   mode, sampler, context, queue, guard and rewind eligibility checks.
2. In `OxeEngine` reuse the pending flush and workspace bookkeeping from
   `decode_spec`. Call `d.try_sampled_tree(&self.eng, &self.pool, token,
   &mut out, choose)`. On success copy rows using `d.last_path()` and
   `self.eng.logits_lane(lane)`. Keep the bonus in out. Only the anchor and
   the preceding outputs were committed.
3. In Qwen4 `run_dflash2_cycle`, keep the cost-selected topology. Import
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
4. In `generate.rs` at the `spec_probs` decision inside `gen_steps`, try
   this method first under the same sampled guard, strict mode and no
   logit adjustments. Preserve the existing fallback on None. For the
   Leviathan RNG use the request's exact transformed target distribution

   ```rust
   let mut choose = |_: usize, row: &[f32], draft: Option<u32>| {
       let dist = target_distribution(row, &p.sampling);
       model::spec_tree::leviathan(
           dist.iter().copied(), draft, |id| f64::from(Some(id) == draft),
           || splitmix64_next_f64(&mut run.leviathan_rng),
       )
   };
   ```

   For a fixed-seed direct-sampler contract, use a cloned request sampler
   with the same per-row sample and accept transitions and advance the real
   sampler only as tokens are consumed. Keep the existing path for requests
   whose sampler state cannot be reproduced.
5. For outputs y and rows r of equal length m, install r[0] in run.logits
   and Some(y[0]) in run.next_tok. Queue
   `(y[i-1], NextRow::Sampled(y[i], r[i]))` for i in 1..m, moving the rows.
   Reset spec_used to zero and update last_drafted from the counter delta.
   Skip the linear rejection helper for this batch. The queue has m-1
   entries, so n_past minus queue length counts the anchor exactly once.
   Keep `spec_rewind(1 + spec_used)` on early exit and test EOG, cancellation,
   tracing, n_probs and partial consumption before rollout.

## Verification scope

The ARM64 model tests under QEMU exercised synthetic MiniCPM5, all 16 lane
logits by bit pattern, a noncontiguous path, rewind, subsequent serial
decode and DSpark feature/SAM alignment. The existing F16/KV8 tree and
12/16-lane tests also cover the backend. The GDN portion of the existing
`fg_selftest_tree` was compiled separately with its NEON kernels and run
under QEMU (8/16 lanes, drop and replay). The production ggml archives
needed for a full Qwen4 graph run were unavailable. No server or hardware
benchmark is claimed.
