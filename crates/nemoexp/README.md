# NemoChonk Nano preview

For the experimental macOS sparse attention path, see [Metal DSA verification and synthetic benchmarks](METAL_DSA.md).

For in-process VTCM drafter training and evaluation, see [nemo_distill](../../docs/nemo-distill.md).

This experimental CPU engine runs the text trunk and the native MTP layer.
It accepts the Mistral preview directory with four indexed consolidated
safetensors shards and Tekken, or the ggml-org 41-block MXFP4 GGUF.
The vision encoder and projector are unused.

```sh
oxe models add /models/NemoChonk-Nano-95B-A7B-Preview --id nano
oxe run nano "What is a delta rule?"
oxe serve --model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --listen 127.0.0.1:8087
```

Direct paths also work with `oxe run`. A direct launch uses the temporary
model alias `local`. The default context is 8192. Use `--ctx-size` on
oxe-server to change it. Pass `--spec-type none` for plain decode. Set
`--spec-type mtp --spec-draft-n-max 3` to isolate native drafting from SAM.

## CPU backends

Set `OXE_NEMO_THREADS=8` for eight persistent compute workers. The default
uses the available CPU count, capped at 8. A separate three-worker pool
handles cold expert conversion and fallback reads. On Linux, use
`--oxe-cpus 0-7` and `OXE_NEMO_IO_CPUS=8-11` on a 12-core X Elite to
isolate compute from cold readers and the warmup producer. An explicit compute mask
pins one worker per available selected CPU. Pinned readers submit io_uring
requests so their kernel workers inherit the I/O affinity.

For a phase split on the same machine, use `--oxe-cpus 0-9`,
`OXE_NEMO_PREFILL_IO_CPUS=10-11`, `OXE_NEMO_DECODE_THREADS=8` and
`OXE_NEMO_IO_CPUS=8-11`. Prefill calls with a batch wider than eight
use ten compute workers. Decode, MTP bursts and narrow calls use the first
eight. Each phase reuses its own compute pool, readers and ring. The I/O
masks select eligible cores for the three readers and kernel workers.

- `OXE_NEMO_DENSE_QUANT=bf16` is the default. It retains checkpoint precision
  and uses FP32 activations for routed w1.
- `OXE_NEMO_DENSE_QUANT=q8_0` packs BF16 projections and the output head at
  load time. Each 32-value block uses 32 signed bytes and a BF16 peak
  (34 bytes). Input blocks use an FP32 scale (36 bytes),
  including routed w1 inputs. AArch64 CPUs with dotprod use SDOT. Embeddings
  and GDP decay and beta projections retain checkpoint precision. BF16 routers widen to FP32 during scoring.
  Norms, residual weights and recurrent state use FP32.
- `q4_had` applies the same signed Walsh-Hadamard transform to weights
  and inputs of GDP Q, gate, output and shared and dense FFN projections.
  Each 32 weights use 16 packed bytes and one BF16 scale. GDP K, V,
  latent projections and the LM head retain the Wave 4 Q8 policy.
- `q4_had_agg` extends Q4 to GDP V, latent projections and the LM head.
- `q4_had_k` extends `q4_had` to GDP K only.
- `q45_had` uses the same GDP K policy as `q4_had_k` and packs the LM head
  in signed Q5. Each 32 weights use 16 nibble bytes, four sign bytes and
  one FP16 scale (peak magnitude divided by 15). Four rows form an 88-byte
  tile. Q4 and Q5 share the rotated Q8 activations. Both support AArch64
  SDOT and scalar execution.
- `q45_had_v` adds signed Hadamard Q4 for GDP V to `q45_had`. DSA V
  and latent projections keep the Wave 4 Q8 policy for BF16 sources.
- `q4_had_head` extends `q4_had` to the LM head only, using Q4. GDP K/V
  and latent projections retain the Wave 4 Q8 policy.
- `all_q4_head_q5` packs the LM head in progressive signed Hadamard Q5
  (4+1 planes for exact 0-ULP argmax screening) and all other eligible
  dense projections (GDP Q/K/V/O/G, DSA/indexer, latent, dense/shared FFNs,
  MTP `eh_proj`) in Q4 Hadamard.
- `kl_arbitrage` starts from `all_q4_head_q5` and retains checkpoint
  precision for all 32 trunk GDP output projections, all 28 shared W2
  matrices, shared W1 at checkpoint stages 9, 45, 64 and 66 (blocks 5,
  25, 36 and 37), and both dense projections at stage 71.

Compact CPU modes use Q8 for routed W1 inputs. The selected mode determines resident
memory admission and snapshot compatibility.

Quantization changes logits. Use the same token IDs and prompt schedule
when comparing backends. Test speculative parity separately within each
backend. For throughput comparisons, use a separate hotset path per run
or disable profile replay and report the cache conditions.

## Experimental Metal recurrence and compact MoE

On Apple Silicon, `OXE_NEMO_METAL=experimental` enables a single FP32 GDP
dispatch for 1–256 rows, including an optional first-token snapshot. It
also allows compact dense modes to send the original FP32 latent to local
Metal experts. The CPU fallback quantizes compact expert inputs, so changing
the execution path can change logits. The experimental mode has a separate
state identity. Existing `on` and `auto` settings keep their previous gates.

Use `OXE_NEMO_METAL_ASYNC=on` to overlap resident expert work with the
mixer and shared FFN. STQ groups share a command buffer up to 80 padded
rows. CPU consumers still join before reading results or reusing weights.
Run the ignored `gdp_recurrent`, `recurrent_prefix_replay`, `metal_decode_parity`
and `scoped_completion` tests separately on the GPU with optimized builds.
The compact KL test uses a miniature model. Full checkpoint validation
is still required before changing defaults.

## Experimental Hexagon prefill

Set `OXE_NEMO_HMX_PREFILL=1` with `npu-device` for physical W8A8 execution,
or use `emu` with `npu-prefill` for functional tests. CPU is the default.
With `OXE_NEMO_PREFILL_BATCH=4096`, one routed expert sweep overlaps four
1024-row mixer tiles by default, or eight with `OXE_NEMO_MIXER_TILE=512`.
Tiles of at least 64 rows offload GDP Q/K/V, gate and
output projections, dense/shared FFNs and both MoE latent projections.
The BF16 router, smaller tails and decode stay on CPU.
A dedicated submit thread runs the blocking calls. Compute workers pack
activations and unpack GDP results directly into flat scratch.

`hmx_dsp_ns` converts the backend's reported DSP microseconds to nanoseconds
and can be zero on emulation. `hmx_marshal_ns` measures host packing and
unpacking wall time. These times overlap CPU work and exclude RPC transport
and queueing. The v4 HMX fingerprint separates CPU and previous HMX snapshots.
It includes tile size and, with `OXE_NEMO_HMX_WIDE_KBLK=1`, each packed
matrix’s block size, pass count and shift. Add `OXE_NEMO_HMX_2PASS=1` to
try shifted readout. FWHT64 alone cannot guarantee overflow safety.
The packer checks the worst case over all signed A8 inputs, which can
require larger shifts than the automatic defaults. These settings remain
experimental pending the Yoga 62-position full-logit KL gate.
An accelerator failure resets the session and disables HMX until restart.

With HMX prefill enabled, set `OXE_NEMO_HMX_EXPERTS=1` to try fused
routed experts. The reader pool repacks MXFP4 into alternating W8A8
banks while CPU experts and the accelerator run. The default selects the
busiest 40% of experts with at least 64 rows in each block, rounding down.
Tune these limits with `OXE_NEMO_HMX_EXPERT_FRAC` and
`OXE_NEMO_HMX_EXPERT_MIN_ROWS`. Expert settings and capability fallback
are part of the snapshot identity. Compare `hmx_experts` and
`hmx_expert_ms` alongside whole-prompt wall time. This backend stays
opt-in pending physical Yoga 4K throughput and full-logit KL checks.

The expert packer tries three-pass W1 at width 768 when every row spans
at most three exponent steps and the raw dot fits signed 24 bits. W2
tries two-pass unsigned readout at width 1024, then 512. Each chunk must
satisfy `255 * sum(abs(q_w)) <= 32767 << shift` at shift 5 or 4 respectively.
Each retry repacks from MXFP4 with independent scales. Either matrix can
fall back to width 256 with three passes. These choices are independent
of the dense projection flags.

## Storage and memory

The official shard headers describe BF16 text matrices, F32 router biases,
and U8 packed routed weights with separate exponent bytes. As in the
[upstream converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/nemochonk.py),
BF16 tensors with training scales are used directly. The loader also
supports E4M3FN matrices with one UE8M0 scale per 32 input columns.
The default head uses FP32 arithmetic.

Admission uses the selected resident matrix sizes, including embeddings,
output, compact BF16 routers and vectors. It also reserves 11,520 bytes per
position for nine FP16 attention/indexer caches, 512 bytes per position
for bookkeeping and 3 GiB of headroom. Linux considers finite cgroup
limits. Each expert slot uses 3,342,336 bytes. The minimum of 80 slots
covers eight disjoint top-ten routes.

By default the arena budget covers the entire configured context. With
`oxe-server --kv-grow --ctx-size 131072`, Nano initially budgets 8192
positions, capped by the context size. This leaves room for about 442
additional expert slots before the slot limit. Before prefill or a burst
crosses that reservation, Nano rounds the required capacity up to the next
8192 positions, checks available memory and retires free slots followed by
the least frequently used experts. Growth fails before decoding if the
remaining arena or memory headroom is insufficient.

Library callers can use `session.shared().new_session()` to start another
empty sequence sharing the weights, compute pool and expert cache. Each
additional session is charged for its own KV and 128 MiB for recurrent
state and workspace. The cache lock serializes prefill and burst calls.
Dropping a session releases its reservation. Resetting a sequence retains
its allocated capacity for reuse.

Linux submits one io_uring batch before the mixer. With one or two misses
an aligned contiguous 816-page record uses four 204-page reads. GGUF
usually stores w1 and w2 separately, so each 408-page matrix uses two
reads. Separate safetensors code and scale ranges require two reads per
384-page code tensor and one per 24-page scale tensor. With three or more
misses each contiguous range uses one read. Unaligned ranges include edge
padding. The fallback uses direct preadv or buffered reads.

The server persists ranked expert IDs and decaying counts under
`~/.cache/local-ai/snapdragon-engine/nemochonk/<fingerprint>/hotset.bin`.
The default key hashes the model identity and, for directories, shard
sizes and modification times. Override it with `--flash-hotset FILE` or
disable it with `--flash-hotset off`. Replay loads up to the current slot
budget before serving, which can increase startup time. Hit rates depend
on prompt similarity and memory. Profiles contain no prompt text or KV.
On replay, `NEMOLF02` counts halve with integer division, including counts
for evicted experts. Earlier hints get newer initial ages within each
partition so the coldest rank loses a count tie. Legacy IDs and
`NEMOLF01` retain their initial counts.

## Reusing prompts and sessions

Use `oxe-server --prefix-cache default` to keep shared system anchors across
restarts. Use `--state-cache default` for conversation checkpoints and
shared 256-token KV blocks. Both disk stores are opt-in. Keep the cache
directory private because the files contain prompt token IDs. For cold
runs, `--prompt-cache off` disables prompt reuse and both disk stores.
The expert hotset has its own switch, `--flash-hotset off`.

Nano resumes only at an exact saved position within the matching prefix.
A shorter match needs an earlier checkpoint or a fresh prefill. The CPU
cache identity includes the model fingerprint, dense quantization mode,
MTP configuration and KV layout. With MTP enabled, a nonempty version 1
checkpoint occupies 31,666,339 bytes plus 11,524 bytes per token, including
token IDs and the FP16 attention and indexer rows. A 4,096-token checkpoint
takes 78,868,643 bytes before the server's outer file header.

`NemoSession::save_state` streams a complete CRC32-protected checkpoint.
`load_state` requires the expected token count and a reader bounded to
that checkpoint. A fresh session reads into reserved KV storage. Replacing
a live sequence needs temporary arena space to preserve the old sequence
through checksum verification.

## Request counters

The Nano server log reports resident hits per routed selection, distinct
cold loads per trunk position evaluated (including rejected positions),
routed activation sparsity and MTP acceptance excluding SAM.
`prefill_misses` counts prompt trunk loads, `decode_misses` counts plain
and speculative verification trunk loads, and `mtp_misses` counts draft
expert loads. Teacher forcing only appends KV. The three counters sum to total cold loads.
`decode_misses_per_tok` divides decode loads by evaluated decode trunk
positions, including rejected positions. Timings are
in milliseconds unless the counter ends in `_ns`.
`router_ns` covers scoring and selection before cache submission,
`latent_proj_ns` combines both latent projections, and `shared_ffn_ns`
and `dense_ffn_ns` start after the mixer returns. Backbone time includes trunk mixers, FFNs and
exposed waits. Mixer and expert totals also include draft work. Head time
includes target and draft projections. NVMe wait includes remaining
conversion and admission after overlap. These counters overlap.
In particular, the router and latent down projection can run concurrently
with attention and the shared FFN. Their sum cannot be subtracted from
backbone time to measure unexplained latency.
With `OXE_NEMO_EXPERT_OVERLAP=1`, `expert_compute_ms` can also overlap
`gdp_ms`, `dsa_ms`, and `shared_ffn_ns` for batches of up to eight rows
and verification windows of up to 24 rows. The router and latent down
projection use `hc_moe_read` and `ffn_pre_exp_norm` on the original streams.
Neither needs the attention output. Up to eight rows, routing submits
the first read group immediately. For wider verification, the shortcut
first computes all resident outputs, since a submission can evict any
resident expert. It then submits the first cold group without waiting for
the mixer. After the join, the engine finishes those reads and evaluates
that group before submitting another. Both phases write by router rank
for one ordered reduction. Set `OXE_NEMO_EXPERT_OVERLAP=auto` to time three pairs
of schedules per session for each GDP/DSA and batch bucket (1, 2, 3–4,
5–8, 9–16, 17–24). Each bucket tracks total prep and body wall time with EWMA weight
0.2 and retries the other schedule every 64 observations.

With `OXE_NEMO_SPIN_POOL=1`, only plain single-row decode uses the sched
team. Multi-session batches above one row, speculative verification and
all prefill calls stay on Rayon.

The trunk MoE wall counters cover disjoint intervals. In tiled prefill,
`moe_prep_wall_ns` measures the router and latent-down join per tile.
`moe_body_wall_ns` measures the join of routed experts with the mixer and
shared FFN across tiles. In the CPU schedule, the split occurs when routing
and latent down join. By default that join also waits for the mixer and
shared FFN, leaving expert evaluation in the body. With expert overlap,
the body includes any remaining wait for the mixer and shared FFN.
Add the two wall counters once and exclude their overlapping branch timers.

## Verification

Use temperature zero and `"verify": true` to compare the committed rows
with plain decoding on the same engine. The server limits replay to 4096
prompt and 256 output tokens. `"exactness": true` requests just the digest.
Both protocols report receipts under `timings`.

The unit fixture retains the stage pattern and scales down tensor widths,
expert count, vocabulary and DSA top-k inside the test. It checks the two
weight encodings, cache eviction, multi-position verification, MTP and
rollback. Production descriptor checks stay fixed to the preview geometry.
The fixture cannot establish full-checkpoint numerical parity with
llama.cpp or live throughput.

## Input contracts

- `Descriptor::from_params` accepts the original JSON bytes. The small test
  fixture retains the validated fields. The 72 stages form 40 trunk blocks.
  Block 40 is a separate attention/MoE draft block reused at depth three.
- `Descriptor::from_gguf` checks the combined export's metadata against that
  geometry, including every KV, dense and expert width. The converter encodes
  the mixer via the KV head count and folds wide residual logits into weights.
  Apply the sigmoid transforms in `gdp_ref` only to original logits. The
  descriptor does not verify individual tensor payloads.
- `gdp_ref::step` takes one head's normalized query and keys, values,
  decay multiplier and three update coefficients. The caller keeps a
  64 × 128 state per head and supplies scratch and output buffers. Capture
  both reads before the mixer write, then RMS-normalize each separately.
- MXFP4 rows use GGML order. Each 17-byte block contains an exponent and
  16 bytes pairing inputs j and j+16. Raw checkpoint code bytes need conversion
  to this layout before use. `gemv` keeps FP32 inputs. `gemv_i8` takes
  already quantized signed inputs and FP32 block multipliers. Its integer dot
  has its own scalar oracle. Quantizing FP32 inputs changes the computation.
- `PackedW2` owns at most one expert's down projection. The engine must
  budget both the source and the packed copy during admission. For finite
  weights, skipping zero activations preserves the dense FP32 AXPY order.
- E4M3FN rows use a separate UE8M0 scale array in row-major block order.
  Both signs of magnitude 127 encode NaN. UE8M0 exponent 255 encodes NaN,
  whereas GGML MXFP4 uses a finite half-scale for exponent 255.

## Microbenchmark

Run `cargo test --locked --release -p nemoexp --lib bench_expert -- --ignored --nocapture`.
Each number is the median of 41 single-thread timings after five warmups.
The synthetic 768 → 4096 → 768 projections are measured separately.
Packing, input quantization and activation generation are outside the timer.
GB/s counts logical packed weight bytes per second. For sparse down projections
it counts codes for active neurons plus scales for blocks containing any
active neuron. Cache-line traffic and end-to-end inference speed require
separate measurements.

Run `cargo test --locked --release -p nemoexp --lib nano_speed -- --ignored --nocapture`
for the full-size synthetic benchmark. It reports one- and eight-worker
medians over 15 runs after three warmups. The timed expert path includes
input quantization, ten resident routed experts and ordered reduction.
The head uses 262,144 rows and 3,072 columns. The GDP mixer includes all
projections, convolution, recurrent updates, gating and normalization.
Weight generation and disk reads are excluded.

Preview measurements on snapdragon-x-plus (Linux aarch64, Snapdragon X Plus,
32 GiB, release build, synthetic Q8_0 projections, 49.82% routed zeros)
are medians in milliseconds per call.

| Operation | 1 worker | 8 workers |
|---|---:|---:|
| Ten resident experts, B=1 | 4.4996 | 1.2202 |
| Vocabulary head, B=1 | 25.1345 | 7.3580 |
| Vocabulary head, B=4 | 63.8953 | 10.3253 |
| GDP mixer, B=1 | 3.0189 | 0.9278 |

These measurements cover individual operations. End-to-end generation,
encrypted-storage latency and profile hit rates require checkpoint runs.

## Native FITQ text engine (library only)

`fitq_nemo::NemoFitq::open(path, residency, context, available_bytes)`
accepts a verified FITQ 2.0 manifest directory or a frozen FITQ 1.0 file.
Keep the checkpoint immutable while open. The loader binds the 72 text
stages, wide residuals and optional MTP layer by name and shape. It skips
vision-only shards. This entry point does not change CLI or server selection.

* Use `NemoFitqResidency::Resident` for mapped projections, or Linux
  `Streamed { hot_bytes }` for a bounded FIFO of compressed expert matrices.
  The latter requires direct I/O. It reads aligned pages on misses and does
  not retry with buffered I/O. Both modes verify payloads at open, so a cold
  start still scans every selected shard.
* `budget()` charges mapped file bytes, excluding only complete cold weight
  pages in streamed mode, plus the hot limit, TQ4 capacity and a 1 GiB
  workspace allowance. Admission also leaves the normal 3 GiB reserve.
  This is capacity planning, not a measurement of peak RSS. Pass available
  memory after accounting for other workloads and any external device buffers.
* Pass token IDs to `prefill` in chunks of 1–64 or call `decode` for one
  row. `draft` predicts from a candidate without committing its MTP state;
  always verify drafts against target logits. `reset` clears recurrent and
  attention state. A failed forward pass resets the sequence.
* Packed and plain8 projections require ARM64 dot product, A8 blocks of
  128 and identity or 128-wide rotations. Exact controls, norms and lookup
  embeddings retain their own storage semantics. Loose expert binaries,
  pruned widths and 64-wide rotations are not frozen `.fitq` inputs.
* The `oxn` feature exposes `prefill_hexagon` for a 64-row tile. Supply
  `oxn::fitq::Staging` sized for the largest query (M=64, K=3072, N=4096,
  plain8 capacity). All mixer queries must be supported input-major FITQ2
  projections with 128-wide output rotation. Other projections stay on ARM64.

Run `cargo test -p nemoexp --release fitq_nemo` on ARM64 Linux. The signed
miniatures use Python 3's standard library. Add `--features oxn` for emulator
integer and full-tile parity. These tests do not certify a full checkpoint or
physical device performance.
