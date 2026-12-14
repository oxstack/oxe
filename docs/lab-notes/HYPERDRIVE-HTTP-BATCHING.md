# Live HTTP batching on Linux ARM64

Based on v0.5.19 (`fb27b13`). The existing HTTP handler already submitted
requests to the continuous driver in `batch.rs`. An important distinction
is that packing verifier lanes does not guarantee a shared attention scan.
Both lanes must still reference the same sealed prefix when verification runs.

## Running it

Set `OXE_HTTP_BATCH=on` before starting oxe-server for up to eight requests.
The default `auto` preserves the four-request default and the existing
recurrent-model policy. `OXE_BATCH_MAX_SEQS=2` through `8` sets an explicit
cap. Either switch can disable batching. For isolated replay start with
`OXE_HTTP_BATCH=off`.

Send concurrent POSTs to `/v1/chat/completions` with strict mode, prompt
caching and identical system messages. Keep WorkspaceSam enabled. On a
keyless loopback listener, omit `X-Oxe-Session` for the default workspace
or use the same explicit session. Keyed listeners, including loopback,
require the same configured API key and the same explicit session.
Independent requests may share a weight pass with private KV. The attention kernel follows `OXE_COHORT_KV`
and the platform and shape checks in `engine/cohort.rs`. Setting it to
`1` opts into the wider supported shapes for experiments.

## Scheduling and isolation

- One worker owns each engine, tokenizer, template, weight set, KV layout
  and precision. The driver starts immediately and exits on an empty FIFO.
  No idle polling thread remains. The default coalescing window is zero.
  With a queued follower, `OXE_HTTP_BATCH_US` allows a condition-variable
  wait until that request reaches the configured age, at most 250 µs.
  OS scheduling can delay wakeup.
- Strict forks require an untainted prefill and matching scope, token
  slices, positions and prefill calls. The last call must supply logits
  when the follower has no suffix. The driver keeps private suffixes on
  the same image through verify and commit. Capturing a second image for
  each suffix would separate the lanes again.
- A primary or late join can take a pristine pool view. Models without
  recurrent layers can rewind to a matching quiet call boundary when
  the user turn differs. Restoring the private view clears the discarded V suffix.
  Recurrent models require a saved boundary. Pool reuse starts at 512
  tokens and is bounded by `OXE_COW_PREFIX_POOL_MB`.
- Admission checks host and ancestor cgroup headroom, transposed KV page
  rounding, remaining private growth, temporary image, scratch and a
  512 MiB reserve. The driver leaves work queued when it cannot fit.
  Fast and turbo requests, snapshots, ephemeral work, structured decoding,
  incompatible sampled speculation and custom grouped prefill schedules
  use serial generation. Persistence and fair slicing retain their own paths.
- Sampling, stop matching, UTF-8 buffering and output limits belong to
  each lane. A full 256-frame SSE queue cancels that lane immediately on
  the batch driver. Async final frames retain the stream timeout. The
  driver commits all verifier results before recycling or promoting slots.

## Reproduction

Run `cargo test --locked -p server --lib http_batch -- --nocapture`.
On Linux ARM64 the mini MiniCPM5 fixture uses two CPU workers, a 1024-token
context, ubatch 64 and a synthetic byte tokenizer. The test enables the
cohort kernel through the model test kit. It records the verifier width,
fork count and scan hits. Serial cold HTTP responses supply the expected
token IDs, probability rows, text, finish reasons and serialized committed
state. Concurrent requests use uneven limits, greedy and seeded sampling,
SSE and JSON. A second pass disconnects one stream after its first token.
The stub additionally exercises a deterministic multi-token stop string.
Run `cargo test --locked -p server --lib cow_staggered_tenants_and_private_tails`
for a deterministic late join after the first token.

### Measurements

The loopback harness times concurrent requests including prefill, HTTP and
test synchronization. The rate counts returned token rows. Gaps measure
client receipt of SSE events with token rows, so buffered tokens can arrive
together. Each row below is one run. Idle samples read process user and
system ticks from Linux procfs over one second. These samples cannot
establish an absolute CPU or latency guarantee.

The x86-64 stub uses a 1 ms simulated decode delay and serial fallback.

| Clients | Aggregate tokens/s | Per-stream p95 gap (µs) |
| ---: | ---: | --- |
| 1 | 775.2 | 4806 |
| 2 | 810.1 | 5015, 1327 |
| 4 | 789.2 | 4893, 1472, 1265, 1309 |
| 8 | 814.5 | 4987, 1292, 1287, 1322, 1292, 1445, 1263, 1333 |

The stub process accumulated 0 idle ticks. Snapdragon throughput, peak
RSS under MemorySwapMax=0 and live service CPU still need device measurements.

The ARM64 binary ran under QEMU user-mode emulation on x86-64 with
`-cpu max`, Arm GNU 14.3, test optimization level 1 and server crate
optimization level 0. These figures include test-only state capture and
host scheduling. They are useful for reproducing the test workload only.
The all-SSE runs required exactly B−1 forks, a packed verification of
width B and positive cohort attention hits at each B above one.

| Clients | Aggregate tokens/s | Per-stream p95 gap (µs) |
| ---: | ---: | --- |
| 1 | 1.1 | 147391 |
| 2 | 2.2 | 372392, 661404 |
| 4 | 4.2 | 489305, 993537, 491806, 494378 |
| 8 | 6.8 | 1010163, 2026814, 712289, 1010446, 1284003, 712622, 711513, 711427 |

Replay exposed a missing UTF-8 replacement character at a length cut
despite identical token IDs and probabilities. The batch finalizer now
flushes the decoder and chat SSE feeds the remaining text to the parser
once. A separate loopback test covers both a split character and an
unfinished stop match.

The corrected ARM64 HTTP run passed all widths, including mixed JSON and
SSE with a disconnected client. Surviving lanes matched serial probability
rows, token IDs, text, finish reasons and serialized KV bytes. The B=8
fork copied 1,658,880 bytes for 540 shared positions. The emulated
process accumulated 0 ticks during its one-second idle sample.
