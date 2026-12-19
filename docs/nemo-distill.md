# Train a VTCM drafter in process

Build the native tool and run a small CPU check without downloading a teacher.

```sh
cargo build --release --locked -p nemoexp --bin nemo_distill
bin=${CARGO_TARGET_DIR:-target}/release/nemo_distill
RAYON_NUM_THREADS=8 "$bin" --synthetic-test --steps 30 --out demo.oxvd01
"$bin" --synthetic-test --eval demo.oxvd01
```

The fixture alternates two three-token transitions with small perturbations
of the hidden state. It exercises all ten full-size matrices. Its acceptance
measures learning on this toy rule only.

## One-command Yoga run

```sh
RAYON_NUM_THREADS=8 "$bin" --live tekken.json --builtin-corpus "$model" "$budget_mib" \
  --qat --steps 448 --eval-warm-kv --out nemochonk-vdraft.oxvd01
```

Supply the matching tokenizer, teacher weights and available MiB. The
built-in corpus replaces the prompt path. It streams 14 training prompts
and then evaluates the reloaded pack on seven separate prompts covering
prose, Rust, Python, C, JSON, Mistral tool calls and reasoning. Only the
built-in prompts enable special-token parsing for markers such as
`[TOOL_CALLS]` and `[THINK]`. The default map ranks **training prompts only**
and fills unused slots by ascending token ID. Check the skipped count for
coverage or supply a representative training-only `--shortlist`. Short
responses and misses can yield fewer than 448 updates. Only the pack is
saved. Replace the training options with `--eval nemochonk-vdraft.oxvd01`
to repeat held-out evaluation.

`--qat` starts at update one. AdamW keeps FP32 master weights. Each forward
pass uses the exporter's symmetric per-row scale (max absolute weight
divided by 127, or 1 for zero rows), nearest-even signed bytes, quantized
activation products and FP16-rounded attention. The straight-through
backward pass uses dequantized operands and differentiates smooth RMSNorm
and softmax through rounding. The reusable byte and widened weight buffers
add about 33 MiB. Without this flag training stays FP32.

For paired synthetic tests add `--stress` to `--synthetic-test` and compare
identical step counts and learning rates with and without `--qat`. This
fixture cycles eight sequences with independent deterministic hidden
noise and scores 64 bursts starting at index 10000. The signed export
delta is mean packed loss minus mean FP32 master loss on identical cold
teacher-forced bursts. Acceptance always uses the reloaded pack.

## Train with Nano

Use the matching 262144-token Tekken JSON and a model path supported by
`NemoSession::open`. Use separate training and held-out prompt files. Each
nonblank line is one UTF-8 prompt, or a JSON object with a string `text` or
`prompt` field for paths ending in `.jsonl`. Lines are limited to 1 MiB.
The tool adds BOS when present and normally reserves 96 generation positions in a
4096-token context. Set `budget_mib` to the available memory budget for
this process. The tool subtracts 256 MiB before opening the teacher.

```sh
"$bin" --build-shortlist tekken.json train.jsonl map.bin
"$bin" --live tekken.json train.jsonl "$model" "$budget_mib" \
  --shortlist map.bin --steps 1000 --unroll 3 --lr 0.0001 \
  --checkpoint-every 100 --out student.oxvd01
"$bin" --live tekken.json heldout.jsonl "$model" "$budget_mib" \
  --eval student.oxvd01
```

The shortlist reserves special IDs and ranks the remaining tokens by corpus
frequency, breaking ties by lower ID. The output contains 8192 distinct
little-endian u32 IDs or a JSON array for a `.json` path. The pack embeds
the map. No hidden states, logits or training examples are written to disk.
Checkpoints atomically replace the output pack and contain inference weights
only. The FNV-1a checksum covers the payload. The header and ID map are
validated separately.

Each prompt resets the session. Greedy generation supplies the seed, then
the top 32 logits after consuming each seed. The student uses a single
FP16-rounded pre-seed state across a burst. It trains on non-overlapping
complete bursts of one to three edges. Training skips bursts with an
unlisted seed or hard label. Teacher probabilities are normalized over the
shortlist intersection. The objective averages KL and hard-label cross
entropy equally. Use two or three positions for query and key gradients.
AdamW uses global norm clipping at 1, weight decay 0.01, linear warmup
for 10% of updates (1 to 100), then cosine decay. Training stops at the
update limit or corpus EOF. The FP32 weights and Adam moments occupy
78.2 MiB. Activations, token lookup, worker stacks, pack verification,
tokenizer and teacher add memory. The gradient pass reconstructs each row
twice from the same tape to avoid another model-sized buffer.

## Interpret the results

- Student tok/s times successful forward, backward and optimizer steps.
  Effective GFLOP/s uses the conventional six matrix FLOPs per weight
  per token (6,832,128 matrix parameters). Teacher compute, checkpoint
  I/O and evaluation are excluded. This is a training metric.
- By default evaluation scores complete three-edge bursts from fresh draft KV.
  Top-1 is first-edge accuracy. Prefix two and three require every earlier
  prediction to match. Missing tokens count as misses. The sum of the three
  rates is mean accepted length. Adding the verified seed gives projected
  tokens per verify. Actual speed also depends on verification cost and KV reuse.
- `--eval-warm-kv` uses up to 3072 generated tokens per live prompt
  (allow 1024 prompt tokens including BOS). Each prompt resets both layers.
  A burst advances the teacher by the seed plus accepted proposals, reusing
  any lookahead. Only accepted rows advance the draft position. A missing
  initial seed breaks continuity. Absolute RoPE continues across 512-slot
  wraps. The host merges 64-slot attention chunks assuming four workers.
  Synthetic warm runs carry history across the fixed fixture bursts.
  `alpha_1`, `alpha_2`, `alpha_3` are unconditional prefix rates,
  `E[L]` is their sum and projected tokens/verify is `1 + E[L]`.
- The host evaluator uses the packed signed INT8 values, per-row scales,
  INT32 dot products, separate hidden and embedding scales, rounded
  activations and FP16 KV. CPU softmax, RMSNorm and reduction order can
  differ from Hexagon HVX. Device agreement and sustained performance need
  a separate hardware run before deployment.

## Personalize a local drafter during use

Use a model-specific OXVD01 pack with speculation enabled. Configure
`OXE_NEMO_VTCM_DRAFTER` for NemoChonk or `OXE_QWEN4_VTCM_DRAFTER` for
Qwen4-35B-A3B. Nemo requires VTCM support. Qwen4 uses the same operation
26 bridge and falls back to CPU emulation when the device is unavailable
or reserved for target prefill. The first of Qwen4’s four residual streams
is zero-padded to 3072 channels. The shortlist must fit the target vocabulary.

In Arcade, **Self-training drafter** defaults to **Auto**. With a pack,
`oxe serve` starts training on the first fast decode (including turbo).
Strict requests in Auto neither train nor propose from the learned pack.
Use `oxe settings set online_distill on` for both modes, `off` for neither,
or `auto` to restore the default. Restart serving after a change. Explicit
per-engine environment values take precedence. Direct server launches
default to training off. A missing base pack creates no worker or queue.

The trainer evaluates the published pack on committed examples before
updating. Live proposals begin at 16 correct top-1 predictions in the last
64 examples and stop below 10. Shadow mode issues no speculative VTCM
steps. Teacher capture and background evaluation still consume resources.
The target verifies every proposal. A fast request retains its own target
arithmetic. No hardware speedup is implied.

For Qwen4 substitute `OXE_QWEN4_` in the options below. Its managed file
is `oxe/vdraft/qwen4-35b-a3b.oxvd01` under the same cache root. Stop serving
before using **Reset learned drafter** or `oxe settings reset-drafter` to
remove both managed files. Custom paths must be cleared separately.

- `OXE_NEMO_ONLINE_DISTILL=1` enables training directly. Explicit 0 or 1
  overrides the saved preference. Default off allocates no queue or worker.
- `OXE_NEMO_ONLINE_DISTILL_INTERVAL` accepts 1 through 65536 live training
  examples per publication and defaults to 256. Replay and rows missing a
  shortlist seed or target winner do not count.
- `OXE_NEMO_ONLINE_DISTILL_SAVE` selects an absolute path for atomic save
  and resume. Direct environment opt-in defaults to memory only. The UI
  preference defaults to `$XDG_CACHE_HOME/oxe/nemo/drafter.oxvd01` or
  `$HOME/.cache/oxe/nemo/drafter.oxvd01`. Set an empty value for memory only.
  Use a separate path per base pack and engine. An existing file must be a
  valid pack with the same shortlist. Restart restores weights with fresh
  optimizer state. Shutdown discards queued and unpublished updates.

Use this on a private engine. All sessions sharing a local arena contribute
to the same weights, which can retain sensitive patterns. Protect the file
like the source data. Disabling training leaves the file in place. Delete it
while stopped to start again from the base pack. No text or traces are
written by this feature. A private sibling temporary file is synced and
renamed only after validation.

The engine reserves 192 MiB beyond the base drafter budget. For committed
decode seeds it copies the preceding hidden state and top 32 target logits
into a 256-entry bounded queue. Provisional bursts wait for rewind or the
next forward. Prompt prefill never contributes examples. Every fourth live
example also draws from a 64-entry replay ring. One private Rayon worker
uses SIMD QAT with best-effort Linux nice +19. It waits for quiet periods
between updates. A new forward never waits for training. An in-flight
operation can still overlap a new forward. Capturing logits and loading a
published pack at a VTCM command boundary have real costs. Measure latency
on your device before enabling this on a busy server.

Only draft proposals change. Target verification and sampling keep their
existing rules. The worker checks finite weights, OXVD01 structure and
checksum, quantized loss and the loss moving average before publication.
Rejected updates reset optimizer state to resume from the last good pack.
Look in Nemo stats for `online_steps`, `online_swaps` (device loads),
`online_dropped`, `online_rejected_updates`, `online_ema_loss` and
`online_generation` (published packs).
