# Qwen4 shared-prompt forests on Linux ARM

This experimental library API is available under
`server::qwen4_engine::qwen4_batch` with the `flash` feature. HTTP scheduling
is unchanged. The experiment targets strict CPU decoding with resident
QSA KV. Live parity and throughput remain unverified.

## Execution

Give `Qwen4ForestBatch::new` a plain engine, a trusted common prompt and
available memory in bytes. The forest owns the engine for its lifetime.
Use a separate forest per trust domain. The caller decides the exact
common prompt and supplies a sampler per fork. The schedule prefills all
but the final shared token, then decodes that token to provide
`prompt_logits()`. Use the same split in isolated comparisons.

Call `fork` to join, then `step` with one input per participating request.
The returned full-vocabulary rows follow input order. Use `sampler` to
sample and accept generated tokens with that request's RNG. Keep a slot
handle while idle. Cancel a handle from any thread or drop all external
handles to release the lane on the next admission. A graph error retires
the forest. There is no relaxed acceptance or draft model in this path.

The native verifier requires one root. The last shared token supplies
that root. Each step interns identical (parent, token) edges, replays the
private paths and reads the requested leaf rows from one tree evaluation.
The graph supplies ancestor masks, position IDs and recurrent transitions.
Restoring the immutable recurrent checkpoint discards the pending native
tree. Only live lanes advance their token journals.

For B fully divergent requests at private depth d the tree needs
`1 + B*d` rows. The limit is the smallest of 25, expert capacity and
remaining graph positions. At width 25, four divergent agents fit six
steps. Beyond that limit the participating lanes switch to serial plain
decoding with private GDN, convolution history and segmented QSA deltas.
Each subsequent step reloads its private KV and rewrites only the final
64-position page. Sustained joint decoding would require native support
for multiple recurrent bases and independent path commits. Increasing
the verifier width alone would still replay growing histories.

## Admission

`OXE_QWEN4_MAX_SLOTS` defaults to 1. Set it to 2 through 8 or `auto`
(up to 8). The caller reserves model, native graph workspace, samplers
and service overhead before passing remaining headroom. Admission
reserves one recurrent checkpoint, token scratch, hidden and logit rows,
then one worst-case recurrent bank, token journal and full remaining KV
capacity per slot. Forking itself copies no KV or recurrent data.
A partially filled four-position indexer pool can overlap by up to
three positions. For anchor length A and serialized row size R, the
avoided duplicate KV payload is `(B-1) * (A - A%4) * R` bytes. This
excludes recurrent banks and allocator overhead.

## Gates and measurements

Run the portable tests with

```sh
cargo test --locked -p server --features flash --lib qwen4_batch
```

On Linux aarch64 set `OXE_MODEL_QWEN4` to the target GGUF and run

```sh
OXE_QWEN4_MAX_SLOTS=8 cargo test --release --locked -p server --features flash \
  --lib qwen4_batch::tests::live_parity_and_throughput -- --ignored --nocapture
```

The harness uses context 4096, eight threads, 2051 shared input tokens
and 16 private steps. It compares greedy IDs and SHA-256 over all finite
FP32 logit bits against independent reset and prefill runs. At B=4 the
second request is replaced before step three. A stale cancellation
is retried after recycling. Rates count committed input rows per second
inside `step`, excluding initial prefill, hashing and sampling. Compare
packed steps and the complete run separately for B=1, 2 and 4. The
B=1 rate includes forest overhead. Record model identity, hardware,
expert residency, peak RSS and swap policy alongside any results.
