# Phase-aware scratch reuse

Set `OXE_PHASE_SCRATCH_TRIM=1` before starting the server. The default keeps scratch warm. Enable trimming where decode or idle memory matters more than the cost of rebuilding buffers on the next prompt.

## Ownership and accounting

The generic server finishes prefill once per whole prompt, idle fill or batch slot, including error and cancellation returns. If either team has a capacity of at least 128 activation rows or at least 16 MiB of estimated written context tiles, both teams release their `Pf` owners. This also releases per-worker buffers and runs the existing Vulkan import cleanup. Decode workers, KV and logits stay live. Per-allocation profiling counters disappear with the allocation.

`retained_pf_scratch_bytes()` measures the written context-sized thread buffers used by admission. It excludes activation storage and allocator overhead. Once trimmed, the next admission must again reserve all prefill thread scratch. Freeing a vector does not guarantee an immediate RSS drop.

The Apple 40-layer chain trims after a chain attempt of at least 2048 rows. Its lock serializes reclamation with GPU completion and publication of KV, recurrent state, residuals and taps. Only owned activation buffers of at least 1 MiB are cleared. The optional owned tap slot has a fixed index even when the call borrows taps. The next chain checks each slot and allocates missing storage.

## Supplementary expert coordinator

`PhaseExpertPool` is a standalone per-layer coordinator. The live streamer continues to use its permanent CPU and rpcmem pools. A future caller must serialize budget decisions across pools and sample physical, available and cgroup headroom after trimming, net of reservations. Never add an estimate of freed scratch to those measurements. An unknown limit should contribute zero until resolved.

1. Call `begin_decode` with that fresh budget. A zero count leaves the supplementary path disabled.
2. Keep a read ticket through kernel completion, including cancellation. Publish only full successful reads. Drop failed tickets. Use resolved addresses synchronously before the next mutation. Record demand separately from speculative reads.
3. Call `try_begin_prefill` before reserving prefill storage. A false result closes submissions and lookups. Drive outstanding I/O to completion and retry. A cancelled transition remains closed and can resume draining later.
4. Only a true result permits prefill. Slot mappings and the arena are gone. Frequency history survives.

## Hardware validation

Repeat a large prompt, decode, reset and replay with trimming off and on. Use the same strict backend, prompt splits, KV layout and token schedule. Compare full logits and generated tokens, including cancellation and cache reuse. On Metal exercise owned and borrowed taps at 2048 and 6144 rows. Track live allocations after copy-out and during decode, peak RSS, time to first token and sustained throughput separately.
