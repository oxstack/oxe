# Strict packed speculation for MiniCPM5 HTTP batches

The starting revision `8cf2acb` already packed variable-length chains in
`Engine::verify_multi_slot`, including per-slot SAM and conditional DSpark
proposals. This change bounds the width of that existing pass, adds an
operator policy, and extends neural drafting to wider MoE batches and
identical full-prompt forks.

## Scheduling

For B active requests (2 through 8), let L be the smaller of 16 and the
engine's configured verify capacity. Each slot reserves one anchor. Its
draft budget is at most `floor(L / B) - 1`, so the sum of chain lengths is
at most `B * floor(L / B) <= L`. At L = 16 the budgets are as follows.

| B | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Drafts per slot | 7 | 4 | 3 | 2 | 1 | 1 | 1 |
| Maximum rows | 16 | 15 | 16 | 15 | 12 | 14 | 16 |

Context space, request depth and the remaining prediction count can
reduce each budget independently. The prediction limit reserves one
winner for correction or bonus. Unused capacity stays idle. A fixed
16-token array and offsets replace an allocation per chain.

* `OXE_BATCH_SPEC=auto` tries the request's own prompt and committed-output
  suffix automaton first. For MoE it retains the previous DSpark limit
  of three proposals per slot at B=2 and uses SAM alone above B=2.
* `on` permits DSpark at all widths, subject to the loaded model's depth,
  confidence and available draft history. Each neural proposal costs
  draft work and a private KV restore. The shared pass is the target pass.
* `off` gives each active slot one anchor. All three settings leave
  single-request speculation under its existing policy.

Only strictly greedy batches without logit adjustments, probability
requests or thinking budgets can draft. Mixed sampling and recurrent
state force anchor-only verification. The HTTP admission policy still
routes fast and turbo requests and incompatible sampled requests to
their existing serial paths. A request can opt out with
`"speculative": false`.

## State and exactness

For input row j the target sees its own prompt and committed prefix,
then rows 0 through j of the same chain. Shared projections use the
packed lane index. Attention and RoPE use the slot's backing and local
position. The driver emits only the target winner at j. It advances to
j+1 only if that winner equals the next proposed input and the request
can continue. Therefore every emitted winner has the same causal inputs
as serial greedy decoding. Numerical equality of the kernels is checked
separately with the synthetic fixture.

If a walk ends at j, commit j+1 inputs. The winner itself remains the
next anchor on continuation. The existing model commit clears rejected
V rows and truncates visible K/V by position. Only committed inputs enter
the SAM and hidden-tap history. Streaming checks stop, EOS, limits and
disconnects at token boundaries, including inside a matching prefix.

Prefill splits and COW eligibility are unchanged. Only a fresh full
fork with identical prompt tokens and a complete leader DSpark snapshot
can copy that snapshot. Partial forks and target-only pool checkouts
can use SAM without inventing neural history. Draft KV is private and
limited to 4096 positions. Pending hidden features are budgeted for
16 rows per slot. Longer bypass runs invalidate the neural snapshot
and retain the SAM.

## Validation on Linux x86_64

The ARM64 runs use `aarch64-unknown-linux-gnu`, the repository's
Oryon Rust target, a cross GCC toolchain and `qemu-aarch64-static -cpu max`.
The fixture is a synthetic three-layer MiniCPM5 MoE with a 64-token
vocabulary, two workers, ubatch 64 and a 1024-token context. Each
comparison starts from a cold serial reference with speculation disabled.
This checks execution paths and bit patterns. It provides no Snapdragon
throughput, latency, RSS, or power measurement.

* `batch_spec_cold_parity` compares nine output tokens, decoded text, all
  partial callbacks, every first-token logit as f32 bits, and serialized
  target state for each slot at B=2, 4 and 8. Both 9-token independent
  and 143-token shared prompts run with DSpark at depth four in `on`.
  The SAM-only cases in `auto` append a 16-token repeated-suffix fixture
  to each prompt. Every slot must draft. SAM must occupy all 16 rows and
  accept at least one draft in the first slot. The synthetic DSpark
  weights produced rejections throughout the observed run. No neural
  acceptance-rate claim follows from this fixture.
* `batch_spec_mixed_walk` injects four explicit winner chains into the
  production verification walk. It checks a full match plus bonus, an
  immediate correction, EOS inside a match and a callback disconnect.
  `batch_spec_budgets` checks widths 2 through 8 and capacities through 32.
* Model tests filtered by `multi_slot_` passed 3/3 under QEMU, including
  quantized KV, forked state and hybrid recurrent coverage.
* The chat microbench passed on x86 and ARM64 QEMU. It checks the warmed
  cached template renders once per call versus twice for the reference.
  The median ratio of five alternating rounds is diagnostic only.

The native `cargo test -p model -p server -p chat` run failed in model.
A repeat with `--no-fail-fast` passed all 35 chat tests and 350 server
tests with 41 server tests ignored. Failures were confined to model
(149 library, 4 fattn, 10 pfattn_kernel and 7 pfg_kernel). The x86 build
has stub kernels and lacks the required target engine and device fixtures.
No model sources were changed. Under ARM64 QEMU the seeded sampling,
primary cancellation and 897-token cold-grid regressions also passed.
The QEMU server checks used the test profile with a server-only opt-level
override of 0 for iteration. The model and kernels retained their test
build settings.

The default optimized ARM64 test profile also passed cold parity, mixed
walk, budgets and the initial short-prompt DSpark SSE check. For the
expanded SSE matrix the test calls the server's `/v1/completions` handler,
reads its SSE channel and compares every parsed `choices` array including
finish reason, with a required final `[DONE]`. Request IDs, timestamps,
timings and transport framing are outside that comparison. The shared
cases require B-1 actual forks. The cold state test and SSE test use
separate requests. Both passed for all 56 slot comparisons each (two draft sources, two prompt shapes and widths 2, 4 and 8).

Formatting, workspace Clippy, ARM64 server Clippy, both environment
documentation checks and the tree scan completed. Existing workspace
warnings remain. The scan reported zero findings.
