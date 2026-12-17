# Qwen4 cooperative multi-root decoding

The experimental `server::qwen4_engine::qwen4_batch::Qwen4MultiRoot`
API uses the `flash` feature on Linux ARM. It accepts a plain strict CPU
engine with resident QSA KV. HTTP routing, the single-request engine and
the [forest API](V090-HYPERION-QWEN4-CONTINUOUS-BATCH.md) are unchanged.

## Driving the coordinator

1. Pass a trusted common token prefix, capacity 2–4 and remaining RAM in
   bytes to `new`. Use an empty prefix for unrelated prompts within the
   same trust domain. Build the batch before serving its first stream.
2. Call `join` with each private suffix. Keep the returned handle. An
   empty suffix on a nonempty prefix has a logit row immediately.
3. Read `logits` for ready streams and supply their next tokens to
   `tick`. Use `greedy` for sparse reserved IDs or keep a sampler per
   request. Call `tick(&[])` when all streams are prefilling.
4. Cancel finished streams, including at the context limit, or drop all
   external handles. The next join or tick reclaims their state. Discard
   the entire batch after any graph failure.

A tick commits at most one token per supplied decoder, then at most one
64-token FIFO prompt chunk. Each live ready stream must get two decode
steps between chunks. An omitted decoder can delay prefill while peers
continue decoding. With no ready streams a tick can always run a chunk.
This bounds intervening prompt work, not wall-clock audio latency.

## State and cost

The coordinator serializes graph calls on one thread team. Switching
roots saves the outgoing GDN state and changed tail pages, then restores
the incoming recurrent state, token history and private pages. This
avoids replay but still copies private KV on switches. The resident
decoder goes first next round to avoid an extra switch. A lone decoder
stays resident.

Slots share one reference-counted prefix descriptor and checkpoint. The
graph owns the actual immutable QSA rows for the batch lifetime. The
private table starts at the last complete four-position indexer pool.
For example, at 8,960 bytes per row, sharing 8,192 rows across four
requests avoids three copies totaling 210 MiB. This is an arithmetic
example, not a measured RSS reduction.

Pass headroom after reserving weights, graph workspace, samplers and
other service allocations. Admission takes the smaller of that cap and
physical/cgroup headroom, reserves the normal service margin and charges
full graph KV plus bounded per-slot state. It assumes no swap. Concurrent
allocations outside the coordinator can still exhaust memory.

## Hardware verification

Run the ignored `live_independent_roots_match_isolated_logits` server
library test with the flash feature and `OXE_MODEL_QWEN4` on Linux ARM.
It compares full logit hashes against isolated strict calls using the same
prefix split and chunk sizes. Measure switch latency, peak RSS and token
spacing on the target before enabling any automatic routing.
