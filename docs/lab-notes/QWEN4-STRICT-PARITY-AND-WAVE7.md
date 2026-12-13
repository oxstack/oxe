# Qwen4 strict parity and Wave 7 on air

Linux AArch64, Apple M2, 8 cores, 2026-12-13. The starting revision was
[`f8d569a`](https://github.com/oxstack/oxe/commit/f8d569a4e5a96d209c95ba60677b6f140a86c9bb).
These are model-free checks on the physical CPU. No Hexagon throughput
or end-to-end generation rate was measured here.

## Where the first mismatch occurs

On the starting revision with assembly enabled, the default graph failed
both compact-selector comparisons at 512 keys and 64 query rows. Q8_0 K
with Q8_0 V and with Q4_0 V each failed the bit comparison. Running
the same binary with `OXE_QSA_UNION=0` passed.

The first rounding difference is already in the query. In each 32-channel
block the retired prefill kernel rounded a normalized query to signed
integers on a 127-step scale. Decode rounds to normalized binary16.
Even with identical masks, that changes QK. Prefill also separated common
keys from singleton keys, rescaled after 64 common keys and folded FP16
partial products into FP32. A neighboring query could change the order
and boundaries for a given row.

Prefill now shares the verify union. Each tile of up to 16 rows retains per-lane
selection, uses logical 256-position buckets and accumulates PV in FP32.
Each head merges its own buckets in ascending order. Workers claim independent tiles on
short contexts with enough query rows. Private partial output is capped
at 512 KiB per worker for 16 heads. Long contexts share the position
table and cap shared partial output at 4 MiB.
The switch remains enabled by default. The parity check compares bytes
for both V types.

## R4 and W8

The R4 record already holds the packed gate, up and down matrices.
Cache hits and file reads supply those same bytes. CPU workers scatter
down projections to the original token and top-k slot. Read completion
order does not define the router reduction order.

The hybrid planner previously chose its HMX share from the first I/O
wave. On a partial cache, that wave depended on the resident set and
the slot count. Moving an expert between HMX and CPU changes its input
precision. A second problem arose when every ready expert was assigned
to HMX. An empty CPU work list could restart CPU execution at index zero.

Hybrid prefill now sorts all routed experts by descending pair count,
breaking ties by expert ID. Groups of 16 fit the minimum 32-slot pool
with one group in flight and one prefetched. Each group uses the same
placement policy across synchronous and asynchronous calls. Its entries
stay pinned through result collection. CPU work starts after the assigned
prefix when there are no slices. This can increase the number of device
submissions and reduce overlap. Device performance needs remeasurement.

The server can group multiple ubatches per cancellation check. With W8
active, graph widths also affect the dense-causal attention decision,
DualPipe split and expert histogram. Qwen4 NPU passes now have a fixed
2,048-row maximum inside the request. Default folded prefill splits
5,504 rows into 2,048 + 2,048 + 1,408 at either requested ubatch size.
With a separate final token, the quiet prefix splits into 2,048 + 2,048 +
1,407 and the final pass has one row. Cache identities changed to exclude prior prefill arithmetic.

## Release boundary

The [X Elite gate](https://github.com/oxstack/oxe/blob/22ac74c9014ba603c12bc34645d4a6e72de606fc/docs/lab-notes/V0519-X-ELITE-GATE.md)
reported a difference at generated token 52. It recorded token IDs
without intermediate logits. To establish device parity, repeat its
5,504-token prompt with the same UD-Q4_K_S weights and DFlash2 draft,
fresh processes, prefix reuse disabled and 65 greedy outputs. Compare
the target logits and IDs for both ubatch settings, plain and speculative
decoding and the two cache quotas. The M2 cannot establish the cause
of that individual device run.

### Device replay procedure

The ignored server test below is an engine-level diagnostic for a device
build. It was not run on M2. Set `OXE_MODEL_QWEN4` to the first target
shard and `OXE_DFLASH2_MODEL` to the BF16 draft. Use the original gate's
device environment with `MemorySwapMax=0` and the default folded tail.

```sh
cargo test --release --locked -p server --features flash-npu-device --lib \
    qwen4_engine::qwen4_strict_gate::device_replay -- --exact --ignored --nocapture
```

The test checks the tokenized Rust source against the input SHA-256 in
the original CSV. It runs eight serial children with a fresh engine each
time. Four compare the winner and SHA-256 of every FP32 vocabulary row
for 65 greedy outputs across plain and DFlash2 at both ubatch sizes.
Four repeat the ID comparison with the optimized argmax APIs. The test
reports the first differing position per case. It requires W8, 331
linears, device activity, and at least two distinct automatically sized
partial quotas among the full-logit runs. It cannot force the exact
235/244 pair. Read the printed quotas before attributing a result to
those settings. The original HTTP gate remains a separate release check.

## Native checks

```sh
for mode in on off; do
    env -u OXE_QSA_UNION OXE_ASM_KERNELS=$mode cargo run --locked --release -p qwen4exp --bin flash-m3 -- selftest
done
cargo test --locked -p qwen4exp --features npu-prefill --lib -- q4_sidecar multi_session_diet_auto_chunks v0518_qsa_position_bucket
cargo test --locked -p qwen4exp --features npu-prefill --lib q4_sidecar_gate_quotas -- --ignored --nocapture
cargo test --locked -p server --features flash-npu --lib qwen4_npu_graph_passes
```

Both release binaries passed attention, executor, dense GEMM, attention
tiles, abort and the fusion checks. All four compact-selector cases for
each V type passed in each binary. Chat split passed its required
width-independent comparisons. Its separate Q6_K and Q8_0 ggml probes
still report width-dependent differences for odd column tails. This
gate does not certify arbitrary chat splits.

The position-bucket test compares against single-row decode through
widths 26 and 33, including remapped positions. The CPU R4 regression
compares 32 and 64 slots over 101 tokens with a hot expert and actual
file misses. It compares every routed FP32 output and eight projected
logits per token by bit pattern, including splits at 16 and 1.

The hybrid regressions use native host scheduling and direct reads with
the software RPC backend. Before the fix, the half-resident fixture
differed at element 2,048 (6.0174103 versus 6.2109375). Afterward the
half-resident case and each of 235 and 244 slots versus 256 passed
batch, launch/wait and split prepare/launch/collect/tail. The larger
fixture covers 193 tokens and 1,544 projected logits per schedule.
The W8 test compares all 704,512 projection outputs for 5,504 rows
at two staging capacities. These fixtures check scheduling and arithmetic
with synthetic weights. They provide no device timing.

## Cost on M2

With assembly off, four workers pinned to CPUs 4–7 and 6,842 keys
by 512 rows, the four-row reference took 67.38 ms and the exact union
took 78.24 ms (median of three best-of-three runs of
`fg_selftest_qsa_union`). Both V formats matched byte for byte. The
union cost 16% more time on this shape. At 6,842 keys by 2,048 rows
the eight-worker library check also returned zero maximum absolute
difference for each format.

## Wave 7 experiments

GCC 16.1.1, CPU 7, 16 lanes, K = 2,048 and 8,192 output rows.
Each verify result is the Wave 6 median divided by the candidate median
over 11 alternating pairs with 60 calls per sample. The first candidate
used fixed-offset paired loads with a single pointer advance per region.
The second used two paired loads and an add for each four-register load.
Q4_K changed the high nibble loop and Q6_K changed the activation loads.

| Experiment | Run 1 | Run 2 |
| --- | ---: | ---: |
| Q4_K fixed offsets | 0.9987× | 0.9979× |
| Q6_K fixed offsets | 1.0034× | 1.0026× |
| Q4_K paired loads plus add | 0.9994× | 0.9989× |
| Q6_K paired loads plus add | 1.0020× | 1.0028× |
| SwiGLU to Q8_K, two iterations unrolled, 512 elements | 1.001× | 1.001× |

The verify harness (`asm_tsunami_a.cpp`) matched the assembly-off
reference for all 835,584 bytes per type across widths 1–16. The gate
test compared complete packed blocks and surrounding guards against
`oxe_w5_gate` on 40 inputs per size at 256, 512, 1,024 and 2,048
elements. Gate timings used 21 alternating pairs. Disassembly showed
no stack references inside either 16-lane SMMLA loop or the unrolled
gate body. The largest median gain was below 0.4% on this core.
No Wave 7 candidate was enabled or retained.

## Repository checks

`cargo test --locked --workspace --no-fail-fast` finished with 1,522
passed, zero failed and 93 ignored. The separate NPU-prefill library
run passed 243 tests with seven ignored, including the large quota test
run separately above. The follow-up `flash-npu` server run filtered
to `qwen4_engine::` passed 53 tests with four ignored. A synthetic
fresh-process check preserved all 65 row fingerprints. The comparison
test caught a one-ULP change in a losing logit at position 51 before
the first changed winner at position 52. These are injected differences.
Formatting, both environment documentation tests and the tree scan passed.
