# v0.9.0 preview — mixed GSQ-RCO experts on Snapdragon X Elite

The three opt-in cartridges use [ISTA-DASLab revision 38e9fe26](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/38e9fe264223145a2c0b52e77d569da0a1161e9f). The existing `qwen4` and automatic selections stay unchanged.

| Pull command | First shard, decimal GB | Distinct gate/up and down pairs |
| --- | ---: | ---: |
| `oxe pull qwen4-gsq-q3-k` | 16.61 | 8 |
| `oxe pull qwen4-gsq-q3-k-xxs` | 14.46 | 6 |
| `oxe pull qwen4-gsq-q4-k-s` | 20.92 | 7 |

Allow another **40.96 GB** on disk for the shared BF16 n-gram table, plus space for each generated expert sidecar. Pull verifies SHA-256 and hard-links the table as shard two in each model directory. The model root must support hard links across those directories. The table stays file-backed. A shard size alone cannot establish a 16 GiB RAM fit.

For a download plan, append `--dry-run`. For example, the equivalent Hub selector for XXS is `hf:ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:Q3_K_XXS`.

## What the checks cover

The first 12,000,001 bytes of each GGUF and the BF16 table were used in sparse files with the published lengths for a metadata-only loader check. All three opened with 1,022 backbone tensors and 32 MTP tensors. Across 120 layers, gate and up always matched. The 17 distinct gate/up and down pairs are recorded in the [machine-readable note](V090-GSQ-RCO-AND-16GB-QWEN4.json).

Q2_K and Q2_0 stay in their native compressed layout. The ARM kernels share unpacked groups across up to eight lanes at a time. Q3_K, Q4_K and Q5_K use the existing 8×8 repack. The LUT4 IQ4_XS kernel consumes Q8_K. Q2_0 consumes Q8_0. Gate and down choose independently, including the stride of each 256-element half of the SwiGLU output.

For partial pools the first miss must preserve every mapped hit in a fitting verification window. Oversized windows keep the existing wave schedule. For two-bit models the planner reserves at least seven eighths of the uniform slots and the native hot tier, then fills the least expensive next layer by resident bytes. It keeps the uniform allocation unless the same byte budget can hold more slots. The streaming speculation heuristic estimates cold bytes from the minimum resident fraction and mean record size, with a 32 MiB incremental read budget per layer. This estimate assumes uniform routing.

## Yoga protocol

Yoga Slim 7x, Snapdragon X Elite, Linux aarch64, 32 GiB installed. CPU builds used `cargo build --release -p server --features flash --bin oxe-server`. The constrained build used `T2B_BENCH=10`, the existing 86-slot per-layer simulation. This caps verification at ten rows and bypasses the automatic SSD width heuristic. The host had swap enabled. Each benchmark ran under `MemorySwapMax=0` and stopped with SIGTERM.

A fresh server per mode ran strict greedy chat completions with reasoning off, no idle reprefill, 4,096 context, 512 ubatch, expert prewarming on and prompt caching disabled. Each request used the same 45-token coding prompt with 32 output tokens. The JSON includes the prompt, server hashes, timing samples, peak process RSS in KiB, cgroup swap peaks in bytes and SHA-256 of response content. The cache count was zero on every request. Expert residency, filesystem caches and the speculative history could still warm between requests. Medians include the first request. Idle ticks count process user and kernel time over a five-second sample after a two-second pause.

### Live GSQ-RCO Q3_K_XXS

The verified first shard ran with Yoga’s existing **IQ4_NL** n-gram table via a separate shard-two link. The published BF16 table was checked only at the header level. The XXS expert sidecar occupied 9.82 GiB. The byte-weighted pool used 3.30 GiB with a minimum of 76 slots per layer.

The initial XXS prefill failed when a worker reused a Q8_0 allocation for wider Q8_K rows. The fix sizes quantized scratch independently of the floating-point row count. A regression test exercises both equal and decreasing row counts across the format change.

| Corrected XXS build | Runs | Prompt tok/s | Decode tok/s | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: |
| Plain | 2 | 9.97 | 4.17 | 6.18 |
| Native MTP depth 3 | 2 | 12.67 | 10.27 | 6.76 |

All four content hashes agreed. Other builds and tests were active, so the timings are exploratory. This run establishes short-prompt operation with the stated pool and PLE. Physical 16 GiB hardware, long context, BF16 inference, Hexagon and benchmark recovery scores remain unverified here.

### UD-Q4_K_S comparison

[Baseline e2c2e823](https://github.com/oxstack/oxe/commit/e2c2e8234572f43d5c2ed5c61151d5be8bfbd7ab) and [preview 113d96fd](https://github.com/oxstack/oxe/commit/113d96fd7fcf0f21174321482a3655bafa65fee4) used the original UD-Q4_K_S shards and sidecar. Their checksums match the [v0.8.0 Yoga record](https://github.com/oxstack/oxe/blob/e2c2e8234572f43d5c2ed5c61151d5be8bfbd7ab/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-X-ELITE.json).

The preliminary 86-slot run during compilation had three requests per mode. Median decode changed from 6.49 to 5.71 tok/s plain and 15.02 to 15.12 tok/s with MTP. The table below reports the sequential repeat after builds and tests, followed by normal pool sizing. Each cell reports baseline → preview.

| Experts per layer | Mode | Requests per build | Whole prompt tok/s | Decode tok/s | HTTP wall seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| 86, 6.07 GiB | Plain | 5 | 18.75 → 20.67 | 8.66 → 11.44 | 6.10 → 5.54 |
| 86, 6.07 GiB | MTP 3 | 5 | 18.83 → 17.65 | 19.59 → 24.13 | 4.02 → 3.76 |
| 256, 18.06 GiB | Plain | 3 | 99.04 → 59.64 | 30.04 → 31.33 | 1.64 → 1.78 |
| 256, 18.06 GiB | MTP 3 | 3 | 80.96 → 78.21 | 92.57 → 103.31 | 1.04 → 1.28 |

At 86 slots MTP decode rose 23.2% in the repeat while prompt throughput fell 6.3%. Both versions used the same allocation for UD-Q4_K_S. The two-bit allocation policy applies only to mixed models containing Q2_K or Q2_0. The repeat compared whole builds and cannot isolate the causal effect of union protection. All normal-pool runs prewarmed 40 of 40 layers.

A nine-request normal-pool plain follow-up reversed the order to baseline first. Median prefill changed from 69.19 to 106.17 tok/s, decode from 31.14 to 31.94 tok/s and wall time from 1.65 to 1.44 s. The direction of the prefill result reversed. This workload cannot establish a general speedup or zero regression.

Across all 62 UD requests the response content had one SHA-256 digest. The four XXS requests shared a separate digest. This checks output text on one greedy workload within each model. It does not establish full-logit parity or sampled decoding quality. Every benchmark group recorded a cgroup swap peak of 0 B, process VmSwap of 0 KiB and zero CPU ticks during its idle sample. Peak preview RSS was 9.67 GiB for the constrained UD repeat and 21.61 GiB for the normal UD comparison.

## Model-free coverage

- Native Q2_K and Q2_0 rows use scalar FP32 unpacking in the tests. Repacked Q3_K, Q4_K and Q5_K use independent row dequantization. The FP32 reference accumulates products of reconstructed weights and reconstructed activation values. Its tolerance is 1e-5 times the larger of one and the sum of absolute products.
- All 17 mixed layouts run through the expert callback with distinct input rows at widths 1 through 25. The output must equal the concatenated single-token results. Separate tests exercise late hits, oversize unions, metadata charges, native hot-slot floors, SSD width and cross-layer scratch growth.
- The four-package test run on Yoga passed 380 tests with 10 ignored. Workspace Clippy passed with warnings denied.
