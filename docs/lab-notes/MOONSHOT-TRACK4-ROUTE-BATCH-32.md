# Track 4 · Route-correlated continuous batching

Base commit `62292f7d4d97427df67f904b61823aa794938113` (v0.6.0).
Set `OXE_BATCH_MAX_SEQS=32` for the wide queue. The unconfigured default stays
at four slots. Explicit `OXE_HTTP_BATCH=on` selects 32 unless capped.
Existing serial policy gates, including persistent stores and unsupported
engines, still apply.

## Scheduling and fairness

The driver reserves a turn for every active slot before it accepts new
arrivals. For B active slots and L available verifier lanes (at most 16),
it partitions the round into ceil(B/L) sweeps, each containing at most
ceil(B/ceil(B/L)) sequences. At B=32 and L=16 there are two sweeps.
The first slot keeps the primary KV. Other slots move with their own KV,
sampler, draft, pending token, stream and cancellation state. Retirement
and primary promotion happen after all commits in the round.

Each sweep starts with its first remaining slot. Fill the sweep by
similarity to that anchor, using floor(1024 × Jaccard) plus 256 for a
matching hash of the first 64 prompt tokens. Empty masks score zero for
route overlap. During multi-sweep MoE rounds, thread zero records the
committed anchor's top-k choices in both MoE execution paths. Each layer
overwrites one of four 64-bit buckets (layer modulo four). The next round
uses those masks. Hash collisions and changes in routing can reduce the
benefit. No score authorizes sharing KV, changes model arithmetic or
accepts a draft. COW still requires the existing workspace, authentication,
prefix contents and prefill grid checks.

A slot cannot age past one round without a turn. At most 31 other slots
can precede it in a round. A slot that moves from first to last across
two full rounds can see up to 62 other slot turns between its own turns.
New arrivals wait for the next admission boundary. A blocked FIFO head
prevents younger requests from passing it. These bounds count service
turns. Prefill, output backpressure and memory availability preclude a
wall-clock guarantee. Speculative slots can emit multiple tokens per turn.

## Expert overlap

A touch counts one distinct expert in one layer and one sweep. In
`cohort_overlap_and_fair_rounds`, 32 alternating slots use two disjoint
sets of eight experts. Both 16-row FIFO sweeps touch all 16 experts.
Grouping reduces **32 to 16 touches per layer (50%)**, or 128 to 64
across four identical layers. This is an exact synthetic count.
At B≤16 with a 16-lane engine all anchors already fit in one sweep.

The AArch64 MiniCPM5 fixture also yielded an exact count. At B=32,
`wide_cold_parity` records the routed anchors of each full-width round.
The eight IDs map to distinct bits and both routed layers have separate
buckets. Counting the same rows in original FIFO order gives 12, 12 and
11 touches. Scheduled order gives 12, 11 and 11. That saves **1 of 35
touches (2.86%)** across the three rounds. This excludes draft rows,
smaller rounds and prefill. It measures expert reuse, without estimating
bytes moved or a speedup.

## Admission

Before removing a follower from the queue, the driver checks Linux
MemAvailable and the available bytes in each finite ancestor cgroup.
It reserves outstanding private KV growth, strided page padding,
recurrent state, sampler and draft scratch, and a history allowance
of 512 bytes plus 128 bytes per requested logprob per token. It leaves
512 MiB free (5 GiB from 131072 context positions). Overflow or missing
headroom blocks extra admissions. A shared fork charges a copy of the
prefix and each private tail and shrinks to a fitting FIFO group before
mapping. The retained image pool keeps its seven-follower limit.

The budget test uses an 8192-token context, 128 MiB KV and 4 MiB history
per slot. Including the reserve, 2624 MiB fits 16 slots and 4736 MiB fits
32. One byte less rejects the last slot in both cases. It also checks
missing headroom and integer overflow. The figures are simulated charges.
Headroom samples cannot reserve memory against unrelated processes.

### Cgroup runs

`wide_cow_cancel_and_late_join` enqueued 16 and 32 requests for the same
25-token prompt. The primary disconnected on its second partial and a
late request joined. All surviving outputs matched the isolated reference.
The following runs used Linux cgroup v2 with `MemorySwapMax=0` and
`OXE_COHORT_KV=1`. Each cell gives peak active width and forked followers.

| MemoryMax | B=16 | B=32 |
| --- | --- | --- |
| 2 GiB | 16 and 15 | 32 and 31 |
| 580 MiB | 9 and 8 | 9 and 7 |
| 512 MiB | serial, 0 | serial, 0 |

All queues drained. At 512 MiB the reserve alone consumed the entire
budget for extra slots. The 2 GiB run also included `wide_cold_parity`.
The last observed cgroup peak was 123711488 bytes with zero OOM events.
The emulator process reached 115960 KiB VmHWM. These are fixture and
emulator measurements. Production model weights and longer contexts
require separate sizing.

## Memoization

`OXE_EXACT_MEMO=on` enables an in-process LRU per server. The default is
off. Successful strict temperature-zero non-streaming generations qualify
when prompt caching is allowed. Ephemeral, snapshot, prefill-only, schema
and logprob requests bypass the cache. The SHA-256 key covers listener
scope, path, query, all parsed header names and values, raw body, resolved
seed and output cap, and actual token IDs. Different formatting or request
IDs can cause misses. Each of 64 entries holds at most 64 KiB of generated
payload (4 MiB total plus metadata). State clears invalidate outstanding
inserts. A hit reports `resume_src=memo`, leaves live KV untouched, and
rebuilds the response envelope. No speed multiplier was measured.

## Validation

Linux x86-64 host with Rust 1.100.0 and QEMU user-mode 11.1.3 for
AArch64 Linux. The model fixture is the repository's synthetic MiniCPM5
with three layers, two routed layers, eight experts and top-k two.
These checks do not establish Snapdragon throughput or DRAM bandwidth.

- `wide_cold_parity` compares all 528 slot results across B=1 through 32
  with isolated greedy runs at speculation depth zero. It checks token IDs,
  text and serialized model state byte for byte with 9–13 prompt tokens
  and 4–6 output tokens. There were zero mismatches.
- The four model tests matching `multi_slot` and `cohort_fork_parity`
  passed, including exact state and logit comparisons. The wide test
  compares output and KV bytes, without recording all intermediate logits.
- Native server tests passed (356 passed, 41 ignored). The HTTP memo test
  checks content, tokens, headers, seeds, strict/fast/turbo and sampling.
  The LRU test covers eviction, oversized payloads and stale inserts.
- `batch_fork_strict_cohorts`, `batch_spec_cold_parity`, `batch_spec_sse`,
  `batch_mixed_cancellation_slot0_leaves_slot1_bit_exact` and
  `batch_slot_recycling_and_zero_cross_tenant_leakage` passed on AArch64.
  The real Hyper listener test `http_batch_minicpm` passed at B=1, 2, 4
  and 8 with socket cancellation, logprob and KV checks. It recorded
  zero idle process CPU ticks in one second. At B=16 and 32 cancellation
  was injected through the driver's partial callback.
- Formatting, workspace Clippy with warnings denied, both environment
  documentation tests and the tracked-tree scan passed.

### Reproduction

On AArch64 Linux, run these from the repository root. The pressure tests
need a cgroup v2 user manager. Build first so compiler memory stays
outside the test budget. For cross builds, add the AArch64 target and use
the built test executable with the QEMU runner inside the cgroup.

```sh
cargo test --locked -p server --lib --no-run
cargo test --locked -p server --lib cohort_overlap_and_fair_rounds
cargo test --locked -p server --lib wide_admission_caps_and_overflow
cargo test --locked -p server --lib exact_memo_http
for limit in 2G 580M 512M
do
  systemd-run --user --wait --pipe --same-dir -p MemorySwapMax=0 \
    -p MemoryMax="$limit" env OXE_COHORT_KV=1 cargo test --locked \
    -p server --lib wide_cow_cancel_and_late_join -- --nocapture
done
systemd-run --user --wait --pipe --same-dir -p MemorySwapMax=0 \
  -p MemoryMax=2G env OXE_COHORT_KV=1 cargo test --locked \
  -p server --lib wide_cold_parity -- --nocapture
```
