# F4 · Batched FITQ 2.0 projections on Apple M4 Pro

Experimental macOS arm64 results against `57dc4979`. The strict fixture
ran 2.86× faster for prefill, 2.38× faster for decode and 2.12× faster for
MTP than the [published v0.11.0 Metal run](V011-W3-FITQ2-METAL-1.md).
CPU remains faster on this four-layer fixture. No default changed.

## Strict session

Release builds used Rust 1.100.1, LTO off and eight codegen units. A clean
export of the base and the F4 binary ran back to back on the same M4 Pro.
Each process ran CPU, Metal, Metal, CPU with fresh sessions and warm mappings.
Each cell is the mean of the two arm medians in milliseconds, with two
warmups and five timed trials per arm. Other compilation was active on
the host. Use the paired comparison for same-host speedups.

| Work | Published Metal | Base rerun | F4 Metal | F4 CPU | Base / F4 Metal |
|---|---:|---:|---:|---:|---:|
| Prefill 25 | 14.993 | 17.796 | 5.238 | 2.534 | 3.40× |
| Decode 8 | 52.961 | 62.889 | 22.236 | 1.724 | 2.83× |
| MTP depth 3 | 19.318 | 23.150 | 9.095 | 0.864 | 2.55× |

The two F4 Metal medians in µs were (5249, 22234, 9103) and
(5226, 22237, 9087). The signed testkit model has hidden and FFN
width 128, two active experts and a 128-entry vocabulary. Decode includes
full logits. MTP includes recursive drafting and verification. Rewind
and replay are checked outside the timing window. Sampled Metal allocation
after binding and each run reached 6,438,912 bytes on F4 and 7,061,504 on
the base. These samples exclude transient peaks. Production checkpoint
throughput and energy use remain unmeasured.

### Where the waits went

For one prefill, eight decode steps and one MTP step, F4 submitted 244
commands. The same projections would require 692 submissions at one per
16-row panel, calculated by summing the rounded-up panel count at encode.
This removes **64.7% of CPU/GPU synchronization points**. All 244 results
still have a host dependency. For batches using at most 256 KiB of scratch
the submitting thread polls completion for up to 165 µs before sleeping.
This consumes CPU time. The ten timed trials made 10, 7, 9, 7, 10, 8, 8,
12, 9 and 7 blocking `waitUntilCompleted` calls, averaging 8.7 or **98.7%
fewer blocking calls**. Scheduling affects this second metric. In the full
test suite one trial needed 66 calls.

The attention group submits packed projections together and can run exact
BF16 gates on the CPU during GPU execution. Routed gate and up projections
share a submission across experts. Down projections share a second one
after the original host SiLU. Both paths cap each wave at 512 input or
routed rows. The reduction preserves router order. Single prepared A8
projections can still enter through the CPU preparation path. The GPU
prepares raw inputs for the grouped paths and head, reusing identical
activation and sign bytes within a batch. A concurrent encoder separates
dependent dispatches with buffer barriers. Each of eight exclusive scratch
slots is held through readback, with a 192 MiB per-batch limit and a
384 MiB aggregate pool limit. Resident shard buffers use residency sets
on macOS 15 and later.

## Isolated projections

Median GPU µs per projection for synthetic K=2048, N=65536. Each trial
times 18 dispatches after three warmup trials. FITQ uses five measured
trials per width and precomputed A8 inputs. The Q4_K control pools both
five-trial arms of the unchanged `linear_bandwidth` probe. For M=25 the
control sums corresponding 16- and 9-row samples before taking the median.
FITQ measures a single 25-row grid directly. These GPU times exclude
activation preparation, host submission and readback.

| Format | M=1 | M=4 | M=8 | M=25 |
|---|---:|---:|---:|---:|
| Q4_K | 417.494 | 660.327 | 1210.897 | 4336.706 |
| Fq3p5 | 338.799 | 585.882 | 1051.907 | 2941.604 |
| Fq4 | 346.725 | 611.042 | 1041.271 | 2910.905 |
| Fq6 | 430.972 | 1000.090 | 1069.852 | 2963.035 |

Fq6 beat Q4_K at 8 and 25 rows and trailed at 1 and 4. Fq4 and Fq3p5
beat the control at all four widths. Fq6 uses wider integer accumulators.
Fq4 packs pairs of centered columns at four rows and applies the remaining
half-unit correction with the original A8 sum.

## Verification

- All 12 ignored `qwen4exp` library tests matching `metal_fitq` passed
  serially. The mixed test compares finite FP32 bits and top two against
  ARM64 for Fq2, Fq2p5, Fq3, Fq3p5, Fq4, Fq6 and T3p5, both input rotations,
  output rotation on and off, 400-channel unrotated tails, and widths
  1–16 and 25. The optional `OXE_METAL_DENSE8=on` mixed and irregular
  panel tests also passed.
- Signed A8 extremes covered 1, 3, 4, 5 and 64 K blocks. Wide Fq4 tests
  covered 33, 513 and 2048 rows. Isolation checks held two leases through
  overlapping submissions, reused caller inputs, rejected invalid inputs
  and undersized arenas, and exercised an error after commit.
- `metal_fitq_end_to_end` checked finite logit bits, draft/verify token IDs
  and replay across CPU and Metal. Session tests covered reset and depths
  1–3.
- Five GPU tests also passed together with four test threads, covering
  batch isolation, mixed rotations, routed projections, sessions and wide
  panels. All 38 non-ignored FITQ tests in the same library passed.
- The server `metal_fitq_materialized_state` test checked CPU snapshot
  bytes, FITQ2ST2 restore, strict reuse after turbo, rewind and replay.
  GGUF Qwen4 35B A3B UD-Q4_K_S `metal_plain_320` matched the published
  strict SHA-256 digest
  `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`
  over five prompts with 64 output tokens each and no draft.
- Formatting, workspace Clippy with warnings denied, the environment
  documentation tests and the tracked-tree SDK scan passed.
