# OXE IR pilot

The MiniCPM5, FLUX.2 Klein, Qwen4 FITQ2 and Nano-95B adapters exercise the compiler on eight-channel
FP32 fixtures with deterministic, tied weights. Existing engines still serve
inference. These tests measure compiler correctness and dispatch overhead.
They do not establish model quality, production throughput or accelerator
qualification.

## Compile and replay

1. Supply an artifact and device specific `PlanKey` to an adapter. The binder
   derives a separate physical key from that identity, the graph, state edges,
   numerics, tile geometry, kernels, layouts and scratch sizes.
2. The graph accepts up to 1,024 regions in topological order. Version zero
   is caller-provided state. Each pilot region updates one slot in place,
   preserving its shape and dtype. Additional control edges point backwards.
   Strict mode requires ordered reductions.
3. Register only synchronous, qualified callbacks. Each successful return
   certifies the declared kernel, complete tiles and fixed copy count.
   The current ABI uses little-endian contiguous rows in host memory and
   permits no dynamic fallback, RPC or mapping. Other macro-ops can be
   described without registering an implementation. Uncovered shapes fail
   binding. All supplied adapters register CPU kernels only.
4. The binder chooses the cheapest fitting registration per region. The
   broker pins persistent slots and retires each temporary span before the
   next region. Serialized dependencies allow scratch reuse. Allocate the
   reported peak once and initialize input state before replay. A failed
   callback invalidates the in-place output and produces no success receipt.
5. A successful replay returns a borrowed aggregate receipt in dispatch order.
   Replaying requires no allocation. The scalar oracle uses separate caller
   workspace and independently evaluates the fixture operations.

MiniCPM5 uses 40 layers with 16 routed contributions and one shared expert.
Decode admits one row and prefill admits 16. Each fixture starts with an
empty attention history. Klein represents conditioning, five double blocks,
20 single blocks and a tiled INT8 convolution with a one-row halo. Its arena
contains 512 bytes of state and 192 bytes of tile scratch. These counts
exclude static code, tape metadata and caller-owned reference buffers.

Use `oxe_ir::family::Family::compile` to lower any fixture to the same
64-byte tape ABI. The two sparse fixtures repeat a seven-region pair of
layers four times. They use fixed causal key selection and a reduced
recurrence. Qwen4 exercises GDN, QSA and eight routed contributions.
Nano exercises GDP, DSA and ten routed contributions. These fixtures
test scheduling and scratch lifetimes with FP32 inputs. Production
quantization, device kernels and placement remain with the engines.

## Completed requests

`oxe decisions --json` and `/_control/v1/decisions` expose
`receipt.status = "Complete"` for finished requests. Text reports
decode tokens per second, with wall throughput for memo hits or zero
decode time. Image latency is in milliseconds. The clock starts at
worker submission or memo lookup and ends during receipt creation.
This excludes transport and upstream rendering. Process-wide page fault
deltas can include unrelated work under concurrency.

The ledger assigns measured wall spans to the reported phase backend.
It counts queue and fair scheduling delays as synchronization. A backend
label describes the phase owner and cannot measure individual instructions
or prove simultaneous device use. Unknown phases and mixed paths without
timing evidence remain unexplained. The accounting gate requires less
than 0.5% unexplained wall time and rejects empty or overcounted runs.
Completion alone provides no guarantee of accounting coverage.

## Live image serving

The serialized image cache accounts for measurable resident bytes and
reserves conservative envelopes for opaque packs. The free-memory sample
already excludes resident bytes. The broker restores that credit once,
reserves the peak working set, then admits retention tiers in order. Checkout
views share backing IDs with their owners. Device cleanup precedes final
lease retirement, including cancellation and eviction.

Successful responses include `oxe.decision` version 1. Its public route
digest identifies a family, resolution, mode, steps and observed backend
classes. It must never be used for model or KV reuse. Route labels and explanations come from a fixed allowlist. Legacy
stage events cannot attest to every executed kernel. Their receipt carries
`fallback_reason = "Incomplete"` and null kernel counters independently
of request status. An unknown backend means the existing stage
does not expose that information.

## Reproduction

```sh
cargo test --locked --release -p oxe-core dispatch_ledger -- --ignored --nocapture
cargo test --locked --release -p oxe-ir family_reservations -- --nocapture
cargo test --locked --release -p oxe-ir zero_ulp -- --nocapture
cargo test --locked --release -p oxe-ir overhead -- --ignored --nocapture
```

The parity test compares the bits after each region and checks the final
arena against full tape replay. The timing test compares identical prebound
callbacks invoked directly and via tape including receipt creation. Both
paths reset the input. It discards one warmup pair, alternates order and
reports the median of 21 batches per path. Run timing in isolation.
