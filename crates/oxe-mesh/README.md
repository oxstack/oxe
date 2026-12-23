# GGUF prompt handoff

For a single prompt, use `Handoff::prefill_handoff` and `serve_handoff`.
Prompts above 8,192 tokens always stream KV in chunks of 64, 128 or 256
tokens. The upper bound is the smallest of the stage capacity, the trained
context and 1,048,576 tokens. Reserve space for local generation when
choosing the prompt length. Admission depends on available memory. Both
sides hold the KV for their assigned layers.

## Persistent remote prefill

Use one authenticated peer and a separate pool per trust scope. Both
sides need matching full-model, single-pass GGUF stages. Persistent
handoff uses `mid = 0` and `streaming_kv = true`. A split-layer pipeline
still starts cold.

1. On the helper, pass a fixed number of fresh stages to
   `RemotePrefixes::new`. Budget for each full context and worker team
   before creating the stages. Call `serve_next` once per exchange. It
   returns the number of reused tokens. A new cold request replaces the
   least recently used entry when the pool is full.
2. On the owner, create a `PersistentPrefix` and call `prefill` with the
   full token sequence. On later turns, `prefill` verifies the supplied
   prefix locally. Use `append` if the caller already has just the delta.
   Both methods send only new token IDs and receive only new KV.
3. Generate locally with `decode`. Its rows are private. Include any
   generated tokens that belong in the next prompt in the next delta.
   Each successful turn advances the shared prompt boundary.
4. On eviction, a divergent prompt or an interrupted transfer, start a
   fresh owner session and send the full prompt. A failed network exchange
   disables decode on that owner. No partial KV is published.

`PrefixMode::Strict` checks the CPU architecture. `PrefixMode::Fast`
permits different architectures in the handshake. Both modes use raw
FP32 activation lanes and lossless F16 KV with either `Raw` or
`ByteShuffleZstd`. The GGUF CPU stage currently requires ARM64.
The prefix identity binds token content, model, mode, arithmetic,
layout, codec and turn boundaries.

Use `PrefillPlanController::decide_with_prefix` with the matching helper
ID and committed prefix length for a warm estimate. The estimate charges
the delta for compute and transfer and the full context for memory.
The helper independently checks the epoch on every connection.
