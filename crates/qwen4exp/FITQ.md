# Qwen4 FITQ text execution

The Linux ARM64 entry point is `qwen4exp::FitqQwen4Engine`. It is separate
from the GGUF graph, expert sidecars, and Vault. It consumes token IDs, not
text. No checkpoint, tokenizer, or device binary is bundled.

## Admission and execution

1. `FitqModel::open(path, false)` reads a FITQ 2 folder manifest and
   `config.json`, or validates a frozen FITQ 1 file with adjacent config.
   For an external draft descriptor use `FitqModel::with_dflash2` instead:
   its `config_sha256` must match the target manifest. This validates the
   binding; it does not run a DFlash2 network.
2. Pass `model.active_weights()?` and `FitqExpertResidency` to
   `FitqAdmissionEstimate::new`. Call `admit` with the **available process
   budget**, not installed RAM. Allow workspace for JSON and descriptors,
   expanded scale vectors, recurrent state, graph intermediates, host staging
   and direct I/O scratch. The KV line is the trunk: 8,960 bytes/token.
   Budget another 896 bytes/token for MTP and round the requested context up
   to 2,048 tokens for allocation. `set_context` checks that separate KV
   allowance before extending the initial 2,048-token session. The estimator
   does not measure free memory or reserve it on the caller's behalf.
3. Keep checkpoint files immutable. `model.load()` validates active tensor
   spans and hashes, including expert payloads even in streamed mode. This
   incurs an initial payload validation pass, not a cold-start speedup.
   Table headers and bounds are checked without scanning PLE payloads;
   verify the whole checkpoint independently before deployment. An optional
   `model.reply_prior()` provides L2 norms for hot placement only.
4. Create a session with `FitqQwen4Engine::new(&views, mode, prior.as_deref(),
   mtp)`. A streamed session reads the highest-ranked complete expert
   triples that fit with aligned direct I/O. Cold reads use the same path.
   When FITQ 2 scales immediately follow a stream, its first direct read
   includes them. The validated scales remain in the fixed metadata budget.
   The weight cache does not grow. Use `Executor::CpuTeam` with a
   persistent pinned pool for either residency mode. For resident Hexagon
   prefill, create one `oxn::fitq::Staging` with `fitq_npu_prefill::CAPACITY`
   and use `Executor::Hybrid(&team, &mut stage)`. The team runs dense
   projections and sparse experts. For each layer, Hybrid overlaps a fused
   MoE command with CPU expert work. It takes the largest buckets with at
   least 64 tokens and a down projection of at least 1,024 outputs, up to
   2,048 padded rows in total. RPC failures abort execution.
5. `prefill` accepts at most 2,048 IDs per call and returns last-position
   logits. `step` consumes one token. `verified_step` and `sampled_step`
   consume a confirmed token and return the next verified token. The MTP
   layer has independent KV. Only the confirmed input advances target state.
   The session is strict-only and has no disk state or shared prefix cache.
   Discard it after execution errors. Do not share state across backend
   identities; any future relaxed cache must clamp both reuse and writes at
   `StrictBoundary::reusable`.

## Greedy bursts

After CPU prefill, pass the first greedy winner to
`speculative_step_with(&mut exec, token, k)` with an MTP session and room
for 1 to 5 proposals plus one bonus token. Append all returned IDs and feed
the last ID into the next call. A mismatch ends the burst at the target
winner. The engine restores recurrent state, convolution histories, pooled
index keys and KV lengths before replaying the accepted input prefix.
Budget about 60 MiB for the recurrent snapshot plus convolution histories.
The MTP cache is primed from target hidden states. Sampled verification
continues to use the single-step API.

## Supported layouts

- Native A8-128 matrix projections with identity or 128-wide rotations;
  BF16, FP16 and FP32 exact views; 128-wide **BF16** n-gram tables.
  FITQ 2 supports vision and MTP exclusion by record, including mixed core
  shards. File numbers are not semantic identifiers.
- Frozen FITQ 1 uses the full-file validator. Mixed files requiring skipped
  payloads, row-coded tables and wider rotations are rejected before full
  validation. FP8 tables are not BF16 and are rejected. A successful metadata
  estimate alone does not imply executable payload compatibility.
- Explicit `Executor::Hexagon` projection buckets require FITQ 2 input-major `fq2p5`, `fq3p5`
  or `fq6`, output rotation and supported dimensions. Physical stripes are
  padded to 64 rows for logical batches of 16 or more. Small buckets use
  native ARM64. Integer parity does not imply identical FP32 reductions.

## ARM64 execution

On Linux, BF16 linear maps with at least 32 outputs divisible by eight
are interleaved once into eight-output panels. The assembly assigns a
separate lane to each output and accumulates products in K order. It
handles up to eight tokens per pass. The FITQ 2 loader discards full
source pages after interleaving. Budget one BF16 panel copy per session
when sharing a checkpoint across sessions.

GDN and QSA share A8 preparation across compatible projections and join
the CPU team once per 16-token block. The down and inject projections
of a 256-output hyperconnection also join once for batches of up to
eight tokens. The packed timer includes both GDN
BF16 gates in this group. For resident 2,048 by 512 experts and up to
eight tokens, teams with fewer than two active experts per worker claim
256-output gate and up tiles, then 1,024-output down tiles. Larger sets
use whole experts. Contributions still sum in route order.

## Reproducible checks

```sh
cargo run --release -p fitq --example dispatch
cargo test --release -p qwen4exp --lib fitq_
cargo test -p qwen4exp --features npu-prefill --lib fitq_npu_prefill
# With the attended device environment and matching FITQ skeleton:
cargo test -p qwen4exp --features npu-device --lib live_fitq -- --ignored --test-threads=1
cargo run --release -p qwen4exp --example fitq-qwen4 -- --model MODEL --threads 7 --prompt-tokens 256 --gen-tokens 32 --warmup on
cargo run --release -p qwen4exp --example fitq-qwen4 -- --model MODEL --threads 7 --prompt-tokens 256 --gen-tokens 32 --warmup on --mtp on --draft-k 4
```

The default run uses quiet placement and one pass. FITQ workers spin for
up to 2 ms before parking. Use `--spin-us 50`, `--spin-us 500` and
`--spin-us 2000` to measure the effect of parking on short projections. Use `--placement all`
for eight workers on an eight-core device. With `--warmup on`, pass 0
measures first use and pass 1 repeats the same workload after a session
reset. Neither pass flushes the filesystem cache. The first generated ID
comes from prefill. Decode timing covers the remaining steps. Compare
the full `ids` arrays across runs. Stage times are exclusive and omit
unclassified work such as routing, normalization and snapshot copies.
Use `--text` for a literal completion prompt and `--streamed-hot-mib 6144`
for a bounded expert cache. Use `--preverified on` only for independently
verified immutable shards.

The test checkpoints are generated, not trained models. They check execution,
cache isolation by session, native routing and verification parity. They do not
establish production checkpoint quality or end-to-end hardware throughput.
