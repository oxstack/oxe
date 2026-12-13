# Wave 5, Wave 6 and Wave 17 on Snapdragon X Elite 12c (X1E80100)

Preview measurements on 13–14 December 2026, based on
`3db5551100530f318ad94736990e51688b83afc6` plus the kernel changes in this
commit. Linux AArch64 7.3.6, 30.72 GiB visible, external power, schedutil,
3.4176 GHz CPU ceiling, boost disabled. Rust 1.100.1 with the repository's
`target-cpu=oryon-1` and GCC 16.1.1. The server used the device backend in
a `MemorySwapMax=0` user scope. Each process finished with SIGTERM and a
wait for DMA release. The installed skeleton was never replaced.

The four-lane residual, RMSNorm and Q8_K path fell from 7,596.0 to
3,082.5 ns at width 2,048. The tuned result is 3.407× the compiler
baseline and 1.402× the prior optimized path. The DSP pass reduced
FastRPC calls by 15.19–29.59% on the six long prompts. Only two of
the six release runs had higher prefill throughput with the pass on.
Qwen4 retained all 65 tokens across both microbatch sizes, including
the corrected token 52.

- [All kernel timings](X-ELITE-WAVE5-6-17-LIVE-KERNELS.csv) include forced
  experiments and older optimized baselines.
- [All HTTP measurements](X-ELITE-WAVE5-6-17-LIVE-HTTP.csv) include input,
  output and audit hashes, per-request counters, cache reuse and wall times.
  Blank fields indicate measurements that were disabled for that series.

## Strict end-to-end checks

Use the same input, weight format and microbatch size for each comparison.
The control had assembly compiled out and the DSP pass off. The two test
arms had assembly on and `OXN_WAVE16_PASS=off` or `on`. Each comparison
covered the entire output ID array and the SHA-256 of every full prediction
row in order. The audit used `OXE_TRIPLE_AUDIT=1`, which selects full logits.
The ordinary release runs checked returned IDs with that audit disabled.

**18 of 18 strict request configurations matched** across the three
audit arms. These cover five requests for each MiniCPM5 format and
four requests for each Qwen4 microbatch size. Each configuration
matched at 0 ULP, including full prediction rows. All 36 uninstrumented
strict requests (pass off and on) also returned the same token arrays.

SHA-256 inputs are consecutive little-endian u32 token IDs or little-endian
f32 prediction values without headers. Each long row covers 65 tokens and
65 × 130,560 or 65 × 248,320 logits. For the other three prompts it covers
129 rows. The full audit table includes prose and both Rust requests.

| Format | Prompt | Microbatch | Output SHA-256 | Logit SHA-256 |
|---|---:|---:|---|---|
| MiniCPM5 W8 | 2112 | 2048 | `f7d3e69ca6af9664a76ae6a2b498241ff1e2dc06f780d44da36b6b5b9ac90c06` | `efb696591255deea7d4e475f1460dc7e7348bfd76d5d9312d994f986fc6561a8` |
| MiniCPM5 W8 | 4160 | 2048 | `3215a513fa3d894c9f53b64c679bef4b65c4a7a5bb56a3b311117eb940693c8d` | `6353d3a3757254d678cba05f506d20833731b7dae0bf33fc16015d60f3591c36` |
| MiniCPM5 W4A8 | 2112 | 2048 | `0ca685e8a6c2225aeae44e9106e435723b1cecd1a6788d180fad3a5f94cbf2ea` | `235f72a7007205ff0f35b8496f707318d397408f1d7eb793521f8ae400ebc220` |
| MiniCPM5 W4A8 | 4160 | 2048 | `bcd9515cedc98099aebbd849949eb2bad96e2348d7fc52b883d3b76254d32278` | `db1d67494d229d264a5526096813832fda2e862a3c6b02ca062161a5cc858f94` |
| Qwen4 W8 | 5504 | 2048 | `26601e6e6c5acf38d2e9e52d598e2e81be6861a9f653b12d1175e75af569963d` | `787b80c08c97ef4a1fa8a56abd2804696867409610161f45ce57cfc969e4554a` |
| Qwen4 W8 | 5504 | 4096 | `26601e6e6c5acf38d2e9e52d598e2e81be6861a9f653b12d1175e75af569963d` | `bd4bf8efac525c002bf1afd478f4d2ce8a84b00b17e7a628931ca6e33f3f8423` |

Qwen4 used prompt SHA-256
`ffeb241560cb4df5a70c3a4281a4a636f35db176211a7c5d772879a31d8d90c8`.
All four assembly-on audits and both assembly-off controls returned
`17667` at one-based position 52 and `15` at 53. All 65 IDs matched across
microbatch sizes, with the same digest as the
[Token 52 regression fixture](ADRENO-DP4ACC-TRIPLE-PROD.md).
The full-logit digests **differ between 2,048 and 4,096**. The 0-ULP result
holds within each microbatch size as the pass or assembly changes.
The minimum cached expert counts per layer were 225/228/240 at 2,048
and 237/241/243 at 4,096 in control/off/on order. Cache membership and
the microbatch schedule are relevant when interpreting the rate samples.

MiniCPM5 W8 uses native quantized projections and the normal routed path.
The W4A8 series explicitly enables `OXN_W4A8_MOE=1` for 27 routed layers.
Its decoding policy is strict, but its quantization changes the input to
the decoder. Its long-output hashes differ from W8. Compare W4A8 only
against its own control. Both formats had 29 dense and 29 fused linears.
W8 used one MoE session with 49 hot slots per layer, W4A8 three with 161.
Qwen4 used 331 dense W8 linears and 12 hot RPC-memory experts per layer.

## Wave 16 and Wave 17 on Hexagon v73

The local Hexagon SDK 6.7.0.0 archive supplied Hexagon Clang 21.0.04.
The tools ran through user-mode x86-64 emulation with a private sysroot.
Built `npu/oxn/dsp/build.sh` into scratch, completing the link and stamp
there. The test alias `liboxn_skel_v73_wave16.so` and scratch loader name
`liboxn_skel_v73.so` contained the same bytes. The scratch directory was
first on `DSP_LIBRARY_PATH` and `ADSP_LIBRARY_PATH`. The INFO response
confirmed the selected capability set on the device.

| Skeleton | INFO capabilities | SHA-256 |
|---|---|---|
| Scratch | `0x1ffff` | `dc0e85ec31cdd37af36d72743b5809bd86523894f06af2abbc1c42c0142058ba` |
| Installed user copy | `0xffff` | `a12b6150fd9653576a6962f1e3b85c71e3e65a259c8e29790d43830c513ca59b` |

The installed-skeleton `auto` replay of MiniCPM5 W8 matched the scratch
`off` run for all five requests, including all token and logit hashes,
operations and invocation counts. There were zero full-pass commands,
zero RPC or DSP errors and no latched failure. Disassembly of the scratch
v73 batch dispatcher and locked execution, MoE and W8A8 HMX driver
functions showed no HVX instructions in those T0 paths.

### One invocation per resident command list

The [Wave 16 differential](WAVE16-DSP-1RPC.md) replayed 256 dependent
projections. Individual calls took 16.331143 ms in total versus 0.835104 ms
in one invocation (769 µs on DSP, 859,608 cycles, 12,288 peak kernel VTCM
bytes). Outputs matched bit for bit. At T=1,024 and K=2,048 the dense
FF=8,192 median was 6,398 µs DSP / 6,462.0 µs RPC. The routed FF=512
median was 901 µs DSP / 965.4 µs RPC.

The [Wave 17 layer test](WAVE17-DSP-ENGINE-WIRE.md) used the same device.

| Synthetic layer | Standalone | Off | Auto | On | FP16 values per run | Mismatches |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 routed | 15 | 6 | 4 | 4 | 28,672 | 0 |
| Nanbeige dense | 10 | 3 | 3 | 3 | 18,432 | 0 |

### Whole requests with the scratch skeleton

The pass can group operations already on the same session whose inputs
are ready. CPU dependencies, staging and changes of session still require
multiple invocations. Off retains the short batches. Each row is one
uncached whole-prompt measurement per arm, with assembly on throughout.
Prefill is in tok/s. The call count spans the HTTP completion, excluding
startup, warmup, tokenization and teardown. It counts successful remote
invocations including resource-mode changes. “Full” counts flagged batches
in the on arm. “Ops” expands each batch by its command count and includes
the same resource commands. All observed return codes and DSP statuses
were zero in the measured requests.

| Configuration | Microbatch | Prompt | Off | On | Rate change | Calls off → on | Fewer calls | Full | Ops off → on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 W8 | 2048 | 2112 | 803.38 | 695.55 | -13.42% | 345 → 263 | 23.77% | 84 | 351 → 351 |
| MiniCPM5 W8 | 2048 | 4160 | 638.16 | 652.08 | +2.18% | 615 → 433 | 29.59% | 213 | 648 → 648 |
| MiniCPM5 W4A8 | 2048 | 2112 | 818.15 | 919.25 | +12.36% | 395 → 302 | 23.54% | 95 | 401 → 401 |
| MiniCPM5 W4A8 | 2048 | 4160 | 740.07 | 722.50 | -2.37% | 705 → 497 | 29.50% | 239 | 738 → 738 |
| Qwen4 W8 | 2048 | 5504 | 279.60 | 278.80 | -0.28% | 1290 → 1020 | 20.93% | 270 | 1290 → 1290 |
| Qwen4 W8 | 4096 | 5504 | 342.44 | 336.57 | -1.71% | 1014 → 860 | 15.19% | 154 | 1014 → 1014 |

The DSP executed the same number of expanded operations for each long
prompt. The two Qwen4 on runs grouped 270 and 154 pairs respectively.
MiniCPM5 W4A8 totals include 6 resource-mode calls at 2,112 tokens and
12 at 4,160 tokens in each arm. The lower call counts were repeatable
where measured twice. Whole-prompt rates moved in both directions.
The observed call savings alone do not justify replacing the installed
skeleton.

The CSV retains the initial MiniCPM5 audit, which overlapped compilation.
The table uses the subsequent `audit` series with builds idle. The
`control`, `initial` and `installed` series establish correctness only.
Use the production runs below for uninstrumented throughput. One sample
per configuration cannot resolve small performance changes.

## Release server throughput

The normal release build ran with the scratch skeleton, without
the RPC observer or logit hashing. MiniCPM5-15B-A2.5B Q4_K_M used DSpark
Q8_0 and an 8,192-token context. Qwen4-35B-A3B UD-Q4_K_S used both shards,
the R4 expert cache, DFlash2 BF16 and a 16,384-token context. The server
used draft depth 7, one sequence, `OXE_NPU_STRICT=1`, `OXE_PLANE_HEAD=auto`,
`OXE_TURBO_SKIP_MOE=off` and no idle reprefill. Qwen4 enabled prewarm.
Each new process received a 16-token warmup followed by prose, fresh Rust,
a warm edit and the long prompt(s). Temperature was zero with EOS ignored.

Long prompts are fixed token slices of `crates/server/src/service.rs`.
Only the edit reused a prefix. MiniCPM5 changes the last function's
parameter name. Qwen4 appends to the function body at the checkpoint.
The input column shows processed + reused tokens. Prefill tok/s divides
only the processed tokens by prompt time. For edits, compare milliseconds
because the suffix is short. Decode uses the server's predicted rate.
HTTP wall time spans the whole completion. The CSV also includes prose.
The first table uses the pass on throughout.

| Model | Microbatch | Mode | Request | Input | Prompt ms | Prefill tok/s | Decode tok/s | HTTP ms |
|---|---:|---|---|---:|---:|---:|---:|---:|
| MiniCPM5 W8 | 2048 | strict | fresh | 357 + 0 | 593.72 | 601.29 | 76.96 | 2270.71 |
| MiniCPM5 W8 | 2048 | strict | warm | 9 + 348 | 55.96 | 160.83 | 78.30 | 1704.13 |
| MiniCPM5 W8 | 2048 | strict | 2112 | 2112 + 0 | 2971.64 | 710.72 | 62.21 | 4018.59 |
| MiniCPM5 W8 | 2048 | strict | 4160 | 4160 + 0 | 6130.82 | 678.54 | 38.59 | 7816.56 |
| MiniCPM5 W8 | 2048 | fast | fresh | 357 + 0 | 524.08 | 681.19 | 86.90 | 2009.38 |
| MiniCPM5 W8 | 2048 | fast | warm | 9 + 348 | 54.80 | 164.23 | 72.44 | 1836.16 |
| MiniCPM5 W8 | 2048 | fast | 2112 | 2112 + 0 | 3027.61 | 697.58 | 47.50 | 4397.24 |
| MiniCPM5 W8 | 2048 | fast | 4160 | 4160 + 0 | 6380.92 | 651.94 | 26.45 | 8839.91 |
| MiniCPM5 W8 | 2048 | turbo | fresh | 357 + 0 | 558.32 | 639.42 | 103.36 | 1807.09 |
| MiniCPM5 W8 | 2048 | turbo | warm | 9 + 348 | 55.25 | 162.90 | 95.91 | 1400.91 |
| MiniCPM5 W8 | 2048 | turbo | 2112 | 2112 + 0 | 3039.81 | 694.78 | 53.74 | 4250.31 |
| MiniCPM5 W8 | 2048 | turbo | 4160 | 4160 + 0 | 6257.54 | 664.80 | 20.51 | 9427.79 |
| MiniCPM5 W4A8 | 2048 | strict | fresh | 357 + 0 | 426.50 | 837.05 | 72.97 | 2195.06 |
| MiniCPM5 W4A8 | 2048 | strict | warm | 9 + 348 | 69.26 | 129.94 | 72.22 | 1856.33 |
| MiniCPM5 W4A8 | 2048 | strict | 2112 | 2112 + 0 | 2581.24 | 818.21 | 49.36 | 3899.36 |
| MiniCPM5 W4A8 | 2048 | strict | 4160 | 4160 + 0 | 5683.87 | 731.90 | 47.47 | 7054.63 |
| Qwen4 W8 | 2048 | strict | fresh | 429 + 0 | 4187.41 | 102.45 | 28.86 | 8657.93 |
| Qwen4 W8 | 2048 | strict | warm | 18 + 429 | 636.42 | 28.28 | 51.13 | 3160.18 |
| Qwen4 W8 | 2048 | strict | 5504 | 5504 + 0 | 19967.16 | 275.65 | 27.25 | 22353.66 |
| Qwen4 W8 | 4096 | strict | fresh | 429 + 0 | 3496.47 | 122.70 | 32.29 | 7492.23 |
| Qwen4 W8 | 4096 | strict | warm | 18 + 429 | 506.66 | 35.53 | 50.63 | 3055.09 |
| Qwen4 W8 | 4096 | strict | 5504 | 5504 + 0 | 16869.64 | 326.27 | 27.33 | 19254.12 |

Both relaxed aliases reproduced the two Rust answers in this sample.
On prose, their first differences from strict were token 4 (`:fast`)
and token 2 (`:turbo`). On the 2,112-token prompt the first differences
were 13 and 3, and on the 4,160-token prompt they were 6 and 3.
These are relaxed decode measurements, excluded from the strict parity
counts. Prompt processing stayed strict. Higher rates on the fresh Rust
example did not carry over to the long samples.

### Strict release controls

Separate pass-off runs used the same release binary, model settings
and requests. The on runs came first, followed by the off runs in
reverse configuration order. Each process loaded the model afresh.
Rates are tok/s across the whole prompt or the 65 generated tokens.

| Model | Microbatch | Prompt | Prefill off | Prefill on | Change | Decode off | Decode on |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 W8 | 2048 | 2112 | 800.34 | 710.72 | -11.20% | 58.61 | 62.21 |
| MiniCPM5 W8 | 2048 | 4160 | 670.67 | 678.54 | +1.17% | 45.10 | 38.59 |
| MiniCPM5 W4A8 | 2048 | 2112 | 783.64 | 818.21 | +4.41% | 49.64 | 49.36 |
| MiniCPM5 W4A8 | 2048 | 4160 | 752.05 | 731.90 | -2.68% | 44.65 | 47.47 |
| Qwen4 W8 | 2048 | 5504 | 282.83 | 275.65 | -2.54% | 25.53 | 27.25 |
| Qwen4 W8 | 4096 | 5504 | 334.76 | 326.27 | -2.54% | 16.57 | 27.33 |

MiniCPM5 W8 at 2,112 tokens showed the largest loss in both series
(−13.42% with the observer and −11.20% without it). W4A8 at that length
showed the largest gain (+12.36% and +4.41% respectively).
In the release comparison, Qwen4 prefill was 2.54% lower with the pass
at both microbatch sizes. Minimum expert quotas off/on were 242/232 at
2,048 and 243/242 at 4,096. Prewarm can overlap the first requests.
Decode also varied between processes, including a large difference at
4,096. These single observations cannot isolate the effect of batching
from cache state or system load.

## ARM64 kernel measurements

One Oryon core (CPU 4), release profile. Three pinned sweeps in off/on,
on/off, off/on order, taking the median of the three per-build medians.
One off sweep had an outlying slowdown on the large dense fixtures. All
three sweeps are included in the medians.

The compiler arm is a separate `OXE_ASM_KERNELS=off` build (GCC for
C/C++ and LLVM for Rust), including its normal intrinsics. The prior arm
is the optimized reference in the enabled executable. For dense v2 it is
the selected resident packed GEMV. For Qwen4 the same graph source was
compiled in two namespaces with and without `FG_WAVE6`. Each measurement
checks bytes or float bits before timing. Speedup divides compiler time
by candidate time. Times below are ns per call.

| Kernel | Compiler | Prior | ASM | Speedup |
|---|---:|---:|---:|---:|
| Residual + RMSNorm + Q8_K, 2048 × 4 | 10501.5 | 4322.3 | 3082.5 | 3.407× |
| Residual + RMSNorm + Q8_K, 2048 × 8 | 21571.9 | 9310.7 | 6178.8 | 3.491× |
| GDN 64 | 1567.3 | 1523.4 | 837.4 | 1.872× |
| GDN 128 | 4004.7 | 3939.8 | 2448.2 | 1.636× |
| v1 Q4_K, 64 rows, pattern 1 | 2610.2 | 2329.3 | 2050.3 | 1.273× |
| v1 Q6_K, 64 rows, pattern 3 | 4133.7 | 3707.6 | 1268.5 | 3.259× |
| v2 Q4_K, 64 rows | 2617.6 | 2331.6 | 1844.3 | 1.419× |
| v2 Q4_K, 32768 rows | 1363220.7 | 1158809.7 | 980162.3 | 1.391× |
| v2 Q6_K, 64 rows | 4141.7 | 3707.2 | 1822.5 | 2.273× |
| v2 Q6_K, 32768 rows | 2669809.0 | 2481040.3 | 1225580.7 | 2.178× |
| F16, L=32, D=128, heads=4 | 1545.4 | 676.5 | 632.3 | 2.444× |
| F16, L=256, D=256, heads=4 | 5653.8 | 4562.9 | 4084.4 | 1.384× |
| F16, L=256, D=256, heads=16 | 20655.1 | 18290.3 | 16327.4 | 1.265× |
| Full merge, D=128, chunks=17 | 393.0 | — | 100.1 | 3.926× |
| Full merge, D=256, chunks=64 | 3363.3 | — | 558.7 | 6.020× |
| Qwen4 online, D=128 | 31274.7 | — | 3224.0 | 9.701× |
| Qwen4 online, D=256 | 59777.5 | — | 5617.7 | 10.641× |
| Q8_0 decode, 512 × 256 | 2072.6 | 2016.8 | 1859.9 | 1.114× |
| Q8_0 decode, 2048 × 64 | 2115.1 | 2090.1 | 1876.3 | 1.127× |
| Q4_K decode, 2048 × 8192 | 357002.4 | 306575.0 | 300668.4 | 1.187× |
| Q4_K decode, 2048 × 32768 | 1365842.0 | 1194643.0 | 1158931.0 | 1.179× |

Wave 5 uses nine samples of 500 calls (three full sweeps for large
matrices). Wave 6 uses eleven samples of 250 attention calls, 5,000 merges
or `max(3, floor(100000000 / (rows × K)))` GEMVs. Two-arm samples alternate
order. Online update timings cover 256 steps, 300 calls per sample. Qwen4
checks the accumulator, maximum and mass after every step including signed
zeros, underflow and misaligned input. Its softmax test uses 3,000 calls.
The 31-cell graph case takes the C++ tail in both arms. Full merge includes
the reduction and weight construction. The separate merge leaf in the CSV
uses prepared weights and compares with the prior leaf.

The Wave 5 archive visitor uses the Wave 6 dense leaves for `.oxe2` v2.
All timed archives use K=2,048. For v2, pattern 4 checks finite nonzero
weights and pattern 0 permits zero groups. The larger matrices use
1,024-row chunks.
Compilation, validation, activation setup, resident packing and cold disk I/O
are outside the timer. Dense-false rows cover the older v1 reader too.
Patterns 1 and 3 exercise structured planes and seven silent rows in eight.
Patterns 0, 2 and 4 force the general Rust reader after selective dispatch
declines. The general reader uses inline SDOT and half conversions while decoding
v1 metadata. Its comparison with resident GEMV includes format decoding.
It remains slower and outside automatic selection.
The server used GGUF weights throughout.

### What changed in assembly

- Four 2,048-wide lanes originally took 6,537.9 ns for normalization and
  7,596.0 ns with residual addition, against 3,816.4 and 4,354.6 ns in
  the prior path. Five, six and eight lanes also regressed. Loading row
  descriptors once and zipping adjacent lanes lets paired f64 accumulators
  visit the original sequence of separately rounded f32 squares. The
  residual store still precedes packing. A separate static-buffer PMU
  control (100,000 four-lane residual calls, median of three) went from
  5,216,652,279 to 4,397,552,279 retired user instructions and from
  1,048,784,746 to 1,056,872,328 user cycles. Packed bytes matched. That
  layout did not reproduce the original slowdown or show a cycle saving.
- F16 softmax + PV originally took 4,702.6 ns versus 4,557.1 ns for 256
  positions, width 256 and four heads. The 32-position leaf now reduces
  adjacent channels together while keeping the +0 FMA seed and reduction
  order. The 256-position leaf unrolls the eight blocks and finishes both
  head pairs before advancing to the next V channels.
- The resident Q4_K single-lane path originally took 316,253.4 ns versus
  307,815.8 ns at 8,192 rows. The leaf now interleaves scale and
  minimum words with one ZIP, shortens pointer dependencies and brings
  prefetches closer.
- The four-lane Q8_0 experiment originally took 1,719,809.7 ns versus
  1,698,090.7 ns at 32,768 rows. The leaf now keeps four accumulators in
  caller-saved registers, scans consecutive panels, writes directly to
  four outputs and lets hardware prefetch follow sequential loads.

All timed v2 shapes, selected v1 paths, staging, recurrence, attention,
full merges and native GEMV shapes beat the compiler or graph reference.
The forced four-lane Q4_K cases at 8,192 and 32,768 rows were only
0.935× and 0.934× versus the prior optimized path. Forced Q8 PV at
8 and 16 heads ranged from 0.962× to 1.000× against its prior path.
Both experiments stay disabled in normal dispatch. The default Wave 6
GEMV list remains single-lane Q8_0 at (512, 256) and (2,048, 64) and
single-lane Q4_K at (2,048, 8,192) and (2,048, 32,768), in (K, rows)
order. The Q8 PV default stays at four heads. No eligibility was widened.

The snapshot comparisons use the full deterministic reference buffers
with enabled-build assertions against the ASM output. Both `cmp` checks
passed, including shifted panels, tails and the guarded output spans.
The linked leaf disassembly checks found no stack use or calls.

| Suite | Bytes | SHA-256 in both builds |
|---|---:|---|
| Wave 5 plus dense archive cases | 3,958,144 | `0c5a9c3b0592d2c88f68ae46c49ca021f210dc5a9ee8f7519e2694a806cb353b` |
| Wave 6 | 2,404,092 | `084b558420f5f1bed828a4547f19fd06cc420b15a05d08957634366b55f6fa8d` |

## Test coverage

The kernels-sys library and Wave 5/6 integration tests passed (57 regular
tests). The pinned script also ran the ignored snapshot and speed cases.
The three model Wave 5 tests, the Qwen4 HMX membership regression and
three regular oxn Wave 16 tests passed. Each of `off`, `auto` and `on`
passed five Wave 17 tests across model, oxn and qwen4exp. The live
device checks above ran separately.

## Reproduction

Build with the local FastRPC development files, production ggml and a
separately supplied SDK. Use fresh output directories and serialize the
device runs. Run the device tests under the same no-swap scope as the
server. The kernel script now times both builds on identical inputs. For the
three sweeps above the off and on test executables were built separately
and reused in alternating order.

~~~sh
cargo build --release --locked --features flash,flash-npu-device
CPU=4 bash crates/kernels-sys/tests/asm_wave6.sh
scratch=$(mktemp -d)
bash npu/oxn/dsp/build.sh --out "$scratch/dsp"
export DSP_LIBRARY_PATH="$scratch/dsp;/usr/share/qcom/hexagon/v73"
export ADSP_LIBRARY_PATH="$DSP_LIBRARY_PATH" OXN_ATTENDED=1
cargo test --locked -p oxn --features device --lib wave16_live_differential -- --ignored --nocapture
for pass in off auto on; do
    OXN_WAVE16_PASS=$pass cargo test --locked -p model --features npu-device \
        --lib wave17_live_layers -- --ignored --nocapture --test-threads=1
done
export OXE_TRIPLE_SILICON=off OXN_W8A8=off OXN_WAVE16_PASS=on
export OXN_W4A8_MOE=off OXE_TRIPLE_AUDIT=0
systemd-run --user --scope -p MemorySwapMax=0 python3 -B tools/lab/wave3_http.py \
    mini target/release/oxe-server "$scratch/mini" --wave17-ubatch 2048 --mode strict
~~~

Use `--mode fast` or `--mode turbo` for the other MiniCPM5 aliases, and
`qwen` with `--wave17-ubatch 2048` or `4096` for Qwen4. Set
`OXE_TRIPLE_AUDIT=1` for the strict logit check. Repeat with
`OXN_WAVE16_PASS=off` and a separate `OXE_ASM_KERNELS=off` control
binary with `--asm off`. Use `OXN_W4A8_MOE=1` for the second MiniCPM5
format. Save a separate log for each run.

To reproduce the optional invocation counters, build the audit binaries
with a scratch copy of `npu/oxn/host/oxn_host.c`. In `raw_cmd` after
`h->invoke` and the wall-time sample, emit one line per invocation to
stderr. The ordinary build has no observer.

~~~c
fprintf(stderr, "rpc %u %u %u %u %d %u %x\n", op, (unsigned)si,
        op == OXN_OP_BATCH ? c.a[OXN_BATCH_COUNT] : 1,
        op == OXN_OP_BATCH ? c.a[OXN_BATCH_FLAGS] : 0,
        rc, rsp->status, op == OXN_OP_INFO ? rsp->v[4] : 0);
~~~
