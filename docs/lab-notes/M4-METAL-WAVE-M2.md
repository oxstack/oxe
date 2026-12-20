# Qwen4 Wave M2 on Apple M4 Pro

20 December 2026 · 48 GiB · macOS 27.3 · Qwen4-35B-A3B UD-Q4_K_S · [individual results and GPU timings](M4-METAL-WAVE-M2.json)

Compare [v0.9.3](https://github.com/oxstack/oxe/commit/2b68b7a3323726398d83ad60d8cb0183210fcbf4) with [Wave M1](M4-METAL-WAVE-M1.md) rebased onto that release and a private mapping of the resident R4 expert sidecar. These are local engineering measurements. They do not update release benchmarks.

## Memory diagnosis

The router and Q5_K shader edits in M1 add no host or Metal allocation. The original increase in RSS did not reproduce consistently. In diagnostic processes with compilation running, both v0.9.3 and rebased M1 reached a 26.6 GiB peak physical footprint in vmmap after 16K. Their wait4 RSS peaks were 16.26 and 13.73 GiB. At 4K, vmmap reported the same 20.6 GiB shared memory region total but 11.4 and 9.6 GiB resident. OS page residency varies even with an identical allocation plan.

The full cache preloads 18.06 GiB into anonymous storage before the first request. Its slot boundaries already match the validated R4 sidecar. On eligible Apple Silicon configurations, map that inode privately and publish the identity slot map. Keep the memory admission budget, Metal residency request and synchronization. Partial pools and failed mappings retain queued reads. Idle eviction drops Metal views and restores anonymous storage for subsequent reads. As with GGUF, do not truncate a file in use. A new sidecar is published by rename.

The mapped prototype reached 8.5 GiB peak physical footprint through 16K and 12.92 GiB lifetime RSS across seven requests in the same diagnostic series. Metal still accesses all expert weights. File-backed pages and GPU residency are accounted differently. Neither number measures total unified memory. Startup time is outside this throughput comparison.

## GPU and speculation checks

Separate v0.9.3 profiles used OXE_METAL_STEP_PROFILE=1 on the five shorter cases. Median stage times in ms include rejected proposals. Passes may overlap. Widths reflect the observed schedule. The last column comes from a separate run with OXE_METAL_HEAD_AUDIT=1.

| Rows | GPU | Gate/up | Down | Attention | Head | Argmax | Screen with reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 23.38 | 5.03 | 2.54 | 0.77 | 1.89 | 0.017 | 9.26 |
| 3 | 27.76 | 6.70 | 3.56 | 0.78 | 2.26 | 0.017 | 10.55 |
| 4 | 31.14 | 8.03 | 4.36 | 0.97 | 2.45 | 0.018 | 15.46 |
| 5 | 46.97 | 10.11 | 5.68 | 2.84 | 4.86 | 0.024 | 18.17 |
| 25 | 161.25 | 38.94 | 21.08 | 5.18 | 19.26 | 0.097 | 82.19 |

The screen matched all 147 audited calls. Even eliminating the entire argmax would leave screening slower than full projection. Keep full logits for replay and sampling. QSA dispatches two groups per query token. Splitting the online softmax changes the FP32 running maximum, rescaling and accumulation order even with an ordered merge. No split was applied. The built-in depth-three MTP path handled these requests. The DFlash neural guard and graft accounting were inactive.

The routed kernel already reuses a float4 across the paired gate and up dots and computes SwiGLU in registers. Test two further changes independently on top of the mapped prototype. T dispatches all possible small-batch route slots directly with a zero-count tail. H issues both packed uint4 loads before unpacking. Screen in A M R T H H T R M A order, omitting only 16K. A is the release, M is rebased M1 and R is the mapped prototype.

| Screening means | 4K | Prose | Code | Cold edit | Warm edit | Sampled | RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 629.00 | 66.99 | 70.95 | 118.35 | 151.84 | 78.71 | 18.34 |
| M | 647.64 | 67.75 | 71.29 | 117.51 | 151.75 | 79.63 | 18.15 |
| R | 696.94 | 68.95 | 71.96 | 116.51 | 151.71 | 78.79 | 12.76 |
| T | 695.26 | 68.07 | 71.35 | 117.27 | 151.67 | 78.69 | 12.76 |
| H | 698.82 | 68.49 | 71.75 | 117.65 | 151.70 | 79.77 | 12.75 |

Both T and H lost prose and code relative to R. Revert both. B below uses the private mapping with a second length check on the pinned descriptor.

## Final interleaved comparison

Use Rust 1.100.1 and cargo build --locked --release -p server --features flash --bin oxe-server with the cached pinned ggml archive. Follow the [v0.9.1 standard sweep](V091-APPLE-M4-PRO-FINAL.md#reproduction-and-checks) using APFS clones of both local shards and the R4 sidecar. Start a fresh loopback process with isolated HOME and XDG cache, default 16,384 context, 256/256 slots and six seconds after readiness and prompt preparation. Use live.py prompts from v0.5.18 workspace_sam.rs with thinking off and the first 16,288 and last 32 IDs for the longer prefill. Only warm edit reuses a prefix (985 tokens). Only 16,320 + 64 reports truncation. Sample at temperature 0.6 with seed 42.

Run A and B separately with --spec-type none for ID comparison only. The A control overlapped compilation. Finish compilation and tests before timing AB, BA, AB. Report three-run medians of whole-prompt prefill for the first two rows and server decode rates thereafter in tok/s. RSS is the median macOS wait4 process peak in GiB after SIGTERM. Positive throughput deltas and negative RSS deltas favor B. Background services, clocks and OS caches were uncontrolled.

| Workload | v0.9.3 | M2 | Change |
|---|---:|---:|---:|
| 4,096 input | 628.69 | 691.21 | +9.94% |
| 16,320 input | 658.78 | 685.48 | +4.05% |
| Prose | 68.03 | 67.25 | -1.13% |
| Code | 70.87 | 71.17 | +0.43% |
| Cold edit | 116.21 | 114.95 | -1.08% |
| Warm edit | 151.71 | 151.92 | +0.14% |
| Sampled prose | 78.78 | 79.27 | +0.63% |
| Peak RSS (GiB) | 17.81 | 13.15 | -26.15% |

**Draft.** Prose and cold edit miss the zero-regression gate. All three candidate processes stayed below 16.5 GiB peak RSS. Small decode differences are noisy. These runs do not establish a general decode speedup.

All 42 timed requests (21 per build) matched the token arrays from their respective plain processes and all 42 matched the corresponding [v0.9.1 hashes](V091-APPLE-M4-PRO-FINAL.json) over little-endian uint32 IDs. Input IDs, output text hashes, lengths, cache counts, stop types and truncation matched as well. One seed tests replay. Token agreement cannot certify zero ULP across full logits or establish sampling distribution equivalence.
