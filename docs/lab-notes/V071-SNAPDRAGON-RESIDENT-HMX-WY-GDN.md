# Wave 4B on Snapdragon X Elite

**Keep both experiments opt-in.** Sharing key loads preserved WY results but left Qwen4 throughput flat. Grouping MiniCPM5 expert banks eliminated about 40% of routed submissions. Staging both banks reduces overlap with CPU packing. The shorter prompt and cold edit decode slowed down.

## Live HTTP

Single observations on a 12-core X1E80100, Linux aarch64, 32 GiB, Hexagon v73. Compare the [v0.7.0 showcase source](https://github.com/oxstack/oxe/commit/23cf397a257f3be137d6a7fd8fc401727914c9f6) with [Wave 4B](https://github.com/oxstack/oxe/commit/bcf84dd76e6c748e9c40d79fb67abbfdc097f940). Both were built locally with the same release profile and open FastRPC headers. The installed Open-LLVM skeleton matched the [release measurements](V070-X-ELITE-SHOWCASE.json). See [run data](V071-SNAPDRAGON-RESIDENT-HMX-WY-GDN.json) for binary hashes, timings and response hashes.

Rates are tok/s. Each cell shows baseline → experiment. Prefill counts the whole uncached prompt. Decode uses server generation time. Warm edits replay the same request in the same session with the entire input cached.

| Strict workload | Input / cached / output | Prefill | Decode |
|---|---:|---:|---:|
| MiniCPM5 Q4_K_M | 2129 / 0 / 64 | 633.8 → 602.6 | 45.0 → 43.4 |
| MiniCPM5 Q4_K_M | 4061 / 0 / 64 | 530.0 → 596.6 | 36.6 → 42.1 |
| MiniCPM5 cold edit | 983 / 0 / 192 | 604.1 → 683.8 | 71.1 → 53.7 |
| MiniCPM5 warm edit | 983 / 983 / 192 | — | 194.7 → 214.3 |
| Qwen4 UD-Q4_K_S | 5548 / 0 / 64 | 335.1 → 335.2 | 28.6 → 39.2 |
| Qwen4 cold edit | 985 / 0 / 192 | 276.5 → 279.6 | 91.1 → 88.2 |
| Qwen4 warm edit | 985 / 985 / 192 | — | 140.0 → 112.7 |
| Nanbeige Q6_K | 2414 / 0 / 64 | 409.7 → 437.5 | 29.9 → 23.6 |

| Concurrent strict clients | Output | Wall seconds | Aggregate tok/s |
|---|---:|---:|---:|
| MiniCPM5 B=32 | 2048 | 15.50 → 15.91 | 132.1 → 128.7 |
| Nanbeige B=16 | 1024 | 16.09 → 15.61 | 63.6 → 65.6 |

All 56 greedy responses (4,096 output tokens) matched both the release and Wave 4B plain controls by assistant message hash, finish reason and length. The production strict verifier remained on CPU. Nanbeige uses neither experimental kernel, so its variation illustrates why a single pair cannot establish a speedup or rule out regressions.

Each server ran in a private scope with MemoryMax=26 GiB and MemorySwapMax=0. Process VmSwap at completion and scope peak swap were zero. The host had swap enabled. Peak process VmHWM in GiB was 11.84 → 12.19 for MiniCPM5, 21.62 → 21.68 for Qwen4 and 7.18 → 7.19 for Nanbeige. Median serial request wall time minus prompt and generation time was 2.13 → 1.62 ms, including queueing and client overhead.

## What changed

The starting branch already used a 64-token FP32 WY solve with shorter blocks for large accumulated decay. The [Metal reference](https://github.com/oxstack/oxe/blob/9711a52/crates/metal/src/gdn.metal) uses eight-token blocks. Set `OXE_GDN_PAIRED_GRAM=1` to form both causal Gram products together with NEON. Each 4×8 pair reuses the same right-hand keys. The inner dimension still runs from 0 through 127 in order. Partial four-row groups retain the previous kernel.

Every live coefficient matched bitwise for lengths 4 through 64 in steps of four. The ggml recurrence tests passed at one and eight threads, including strong decay, zero state and tails. In a separate 5,548-token synthetic head with normalized queries and keys, maximum absolute differences from sequential FP32 were 1.30e-8 on outputs and 4.47e-8 on final state. Paired and original WY outputs and states had the same combined SHA-256. The state format and summation order are unchanged.

MiniCPM5 already groups QKV and supports chained SwiGLU/down. Set `OXE_NPU_RESIDENT_MOE=1` to stage a pair of disjoint expert banks or both descriptor tables of a split wave before dispatch. A full-pass session submits one command list, accounts for one physical call and posts one completion per bank. Legacy sessions retain the split pipeline. No additional mapping or DSP binary is needed. CPU attention, normalization and routing still separate submissions. This experiment did not put a whole transformer layer or the KV arena on CDSP.

## Where the time went

Diagnostic runs used the same prompts separately with `OXE_TRIPLE_AUDIT=1`. [The profiler update](https://github.com/oxstack/oxe/commit/05bb0b05d1ef0576f316273e47b767ed15b51d1c) records staged bank packing, validates the switches and restores the executor after profiling. Timings above are from the performance commit before that instrumentation fix.

For Qwen4, `OXE_QWEN4_PROFILE=1` forces separate graph node dispatch for multi-token prefill. The four passes contained 13, 4,096, 1,434 and 5 tokens. With paired products off → on, prompt time was 16.41 → 17.16 s. The GDN node took 1.415 → 1.491 s, attention 2.956 → 2.907 s, routed MoE nodes 4.094 → 4.307 s and nodes named `npu_*` 1.666 → 1.798 s. These are host node intervals, including launch and collection. Backend telemetry separately recorded 1,167 GEMM calls at 4.227 → 4.209 s wall and 4.013 → 4.014 s DSP. The counters overlap. Removing all GDN time from the control would give about 370 tok/s with everything else held constant.

MiniCPM5 used `OXE_PF_TRACE` and `OXE_BATCH_PROFILE=1`. Entries below are milliseconds except submission counts, with resident grouping off → on.

| Prompt | MoE calls | MoE DSP | MoE wall less DSP | Dense backend wall / DSP | CPU attention prep | CPU router |
|---|---:|---:|---:|---:|---:|---:|
| 2129 | 210 → 127 | 723 → 723 | 111 → 28 | 496 / 491 → 497 / 491 | 90 → 114 | 274 → 186 |
| 4061 | 364 → 208 | 1211 → 1211 | 134 → 59 | 1117 / 1099 → 1117 / 1099 | 155 → 168 | 368 → 357 |

DualPipe already prepares one microbatch while another runs on HMX. Time outside the DSP includes host scheduling and waits. The trace combines RMSNorm and RoPE with other preparation, and GPU spans include work until collection. These timings cannot isolate each kernel or assign every gap to FastRPC. The separate `device::probes::doorbell` test measured 4,096 samples with the doorbell enabled. Median empty RPC was 47.71 µs, a one-command echo batch took 5.78 µs and a 64-command batch averaged 0.426 µs per echo at the median. Fewer submissions left DSP work essentially unchanged.

## Strict verification decision

With speculation disabled, the full logit hashes over 64 greedy steps matched with the switches off and on for MiniCPM5 at 2,129 tokens and Qwen4 at 5,548. That implies zero KL between those runs on those rows. This compares the same quantized models. It does not test against FP32 weights.

The attended `wide_device_parity` test feeds eight fixed CPU steps per stream and compares HMX at widths one and four. Width four gives these **evaluated rows/s**, excluding draft generation and speculative acceptance. KL is the maximum first-row KL in nats across streams relative to CPU logits. CPU matches count streams with all eight winners identical.

| Model | B | CPU | HMX | CPU matches | Max KL |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 | 8 | 239.00 | 182.77 | 3/8 | 0.01563 |
| MiniCPM5 | 16 | 277.01 | 297.69 | 6/16 | 0.02148 |
| MiniCPM5 | 32 | 221.06 | 325.11 | 11/32 | 0.02686 |
| Nanbeige | 8 | 122.92 | 59.56 | 6/8 | 0.00284 |
| Nanbeige | 16 | 111.04 | 121.63 | 13/16 | 0.00360 |
| Nanbeige | 32 | 128.48 | 143.52 | 22/32 | 1.50662 |

HMX widths matched on all 448 IDs and logit rows per model in these completed trials. This does not establish speculative acceptance or rewind parity. Nanbeige B=32 reproduced the large KL on two completed runs. An intervening repeat returned nonfinite QKV values at width four, triggered CPU fallback and failed the device test. The table uses the final rerun. At B=16 the preceding run measured 136.69 CPU versus 99.40 HMX. Leave strict verification on CPU until numerical stability, quality and end-to-end parity are proven with isolated cache identities.

The resident service stayed active, returned HTTP 200 on port 8090 and used 0.0% CPU over a 15-second idle sample. Linux workspace tests passed serially. [CI](https://github.com/oxstack/oxe/actions/runs/49485835637) passed on the diagnostic commit, including macOS arm64 core tests, Clippy excluding Flash, resident JIT and release builds.

## Reproduction

Use the templates and character slices in the release JSON against `b019b8c:crates/server/src/workspace_sam.rs`. Run `oxe-server` with `flash-npu-device`, device prefill, 16,384 context, 2,048 microbatch for Qwen4 and 4,096 otherwise. Use MiniCPM5-15B-A2.5B with DSpark, Qwen4-35B-A3B with DFlash2 BF16 and Nanbeige4.3-3B with DFlash2 Q4_K_M. Set draft depth seven for strict and `--spec-type none` for plain. Enable both experimental switches for the candidate and its plain controls. Use fresh servers per model and concurrency level, greedy nonstreaming chat with thinking disabled, prompt caching off except warm and concurrent requests. For concurrency, enable HTTP batching and batch speculation, cap sequences at B and barrier-release the numbered prose prompts. Aggregate time includes prompt processing through the last response.

Both Qwen4 servers finished prewarming 40 layers with all 256 experts. A first baseline with 242 experts and a MiniCPM5 B=32 baseline overlapping file relocation were excluded and repeated. No release charts were updated.
