# M4 Pro Neural Engine alongside resident Metal V3

15 December 2026 · v0.7.2 preview based on [8bee144](https://github.com/oxstack/oxe/commit/8bee144b97447c8af0900da1c1bc2a1198dcc8f1) · Apple M4 Pro, macOS 27.2.1 (26B131) · [raw samples and compute plans](V072-APPLE-ANE-SCOUT.json)

## From experiments to automatic routing

[Main now shares encoder activations and schedules 64-channel panels](https://github.com/oxstack/oxe/blob/63a6afabd45f960b4ec1e585ff8af1644005495e/docs/lab-notes/V072-M4-ENCODER.md). At 1024 tokens the first Qwen3-VL block took 174.72 ms at the service's 12 threads. Use this faster CPU path as the control for any new accelerator work.

We tried removing per-layer model compilation entirely. One public Core ML 6 MIL matmul took two changing FP16 inputs, activations and weights, with no embedded constants for weights. On the same M4 Pro, all eight combinations of operand and output orientation preferred ANE in the compute plan. At 1024×4096×12288, warm medians were **40.35–43.39 ms** even with both buffers already in Core ML layout. Reversing the operands and transpose flags produced the transposed output. We used rank-four tensors with two leading singleton dimensions, activations of 1/16 and weights alternating ±1/32. The first result alternated ±8 on every call. This was a placement and timing probe, with no accuracy claim. [Six predictions per layout](V072-APPLE-ANE-DYNAMIC.json), first discarded for timing. No dynamic-weight route ships.

### Promotion criteria

1. **Encoder**. Test a resident graph only for repeat users of the same weights. With Phase 3 costs, 665 ms of preparation divided by 16.11 ms saved requires 42 uses of one gate just to break even against the older CPU control. Recompute this for the new control. Avoid retaining all 72 models. Count weight conversion, memory pressure, evictions and cold starts. [Core ML specialization can be evicted](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode), so include cache misses. Require measured whole-encoder and image time gains on real prompts, plus conditioning and rendered-image accuracy gates, before routing a shape automatically. Keep strict arithmetic unchanged.
2. **Draft**. Keep Q4_K as the reference. Test overlapping independent work only when both resources have useful inputs ready. Include proposal acceptance, target stalls, first-request latency and resident memory. Require interleaved wins exceeding the repository's 3% noise threshold, exact same-target strict output and replay, cache isolation and sampled distribution checks. A BF16-only improvement cannot justify replacing Q4_K.
3. **Dispatch**. Qualify a hardware, OS, model and shape combination offline. Route the winning cases automatically with an available-memory check and existing CPU fallback. Keep unknown configurations on their proven paths and avoid running calibration during startup or idle time.

## Phase 3 on M4 Pro

[Raw measurements and response hashes](V072-APPLE-ANE-PHASE3.json) · preview based on [1913bb5](https://github.com/oxstack/oxe/commit/1913bb5e1277fb2af7ab1b8105a351b90ab57464) · 48 GiB · macOS 27.2.1 · Rust 1.100.1

**Keep CPU Q4_K as the default.** The previous 60.67 tok/s was already fused. Each of five MIL programs contains three convolutions with SiLU and multiplication between them. The plan checks 15 convolution placements. An eight-row draft step makes five synchronous predictions. The new bridge retains each input array and feature provider across predictions.

| Draft | FFN predictions per full step | Accepted | Decode tok/s | Five requests | Ready | Peak RSS | Idle CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 0 | — | 31.37 | 21.482 s | 4.335 s | 20.42 GiB | 0.0% |
| CPU Q4_K | 0 | 437 | 74.55 | 9.739 s | 4.009 s | 21.36 GiB | 0.0% |
| Per-op ANE W8 | 15 | 369 | 62.97 | 11.403 s | 14.479 s | 21.89 GiB | 0.0% |
| Fused ANE W8 | 5 | 395 | 67.30 | 10.665 s | 9.604 s | 21.98 GiB | 0.0% |
| Fused ANE FP16 with BF16 draft | 5 | 382 | 55.51 | 12.806 s | 7.701 s | 22.08 GiB | 0.0% |
| Fused ANE W8 plus five QKV predictions | 5 | 367 | 65.30 | 11.084 s | 11.115 s | 22.07 GiB | 0.0% |

The four speculative configurations through FP16 matched **28/28** plain message hashes. The separate QKV trial and the final W8 rerun each matched another 7/7. The same five requests, warm-up, replay, CPU target, build settings and SHA-256 procedure as below were used. All measured sets generated 640 tokens, strict with zero prompt cache hits. Median loopback wall time less prompt and decode ranged from 1.22 to 1.29 ms. This covers nonstreaming chat, without a proxy.

The per-op lab build used the original bridge, three independent W8 programs per layer, separate gate and up buffers and CPU FP32 SiLU and multiplication. The QKV lab build concatenated BF16 source matrices into a single W8 2048→2560 projection per layer and split each output into 2048/256/256 channels. Neither control ships. The W8 fusion comparison includes buffer reuse, rounding and acceptance changes. It cannot isolate dispatch cost. After the large-buffer conversion changes, the final W8 rerun reached 65.01 tok/s with 428 accepted, 11.141 s wall, 7.729 s ready, 21.86 GiB peak RSS, 1.25 ms median HTTP residual and 0.0% idle. Run variation limits conclusions about small differences. Attention still reads changing context and draft KV between layers, so combining all five FFNs alone would skip required dependencies.

### Ideogram text encoder

The approximate `CpuAuto` stream tries ANE with `OXE_ANE=1` for gate and up only at exactly 1024×4096×12288. Keep it off for single encodes. Strict CPU, other shapes, Klein and Metal routing are unchanged. The stream prepares and releases one program at a time with a 2 GiB admission check. This avoids retaining 72 large models.

We tested the first language block of [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b), BF16 weights, token IDs 0 through 1023 in order, all unmasked, eight CPU threads. The encoder ran embedding, attention, MLP and residuals through tap 1. Both ANE predictions succeeded on all three passes. Against the CPU FP32 block reference, CpuAuto scored 0.999872 cosine and 1.602% relative L2. ANE gate/up scored 0.999791 cosine, 2.045% relative L2 and 0.999351 worst row cosine.

**Warm projection speedup did not survive preparation.** Seven alternating gate projections on the FP32 block output took a median 20.74 ms with a prepared ANE model versus 36.85 ms with CpuAuto including CPU packing (1.78×). The ANE timing includes activation conversion and retrieval. Dividing large conversions into eight channel ranges reduced the serial bridge median from 70.77 ms. Preparing the gate alone took 665 ms. Median complete block time over three runs was 1.560 s with ANE versus 0.243 s with CpuAuto. The scout's Metal numbers excluded conversion. This experiment measures one real block and provides no full-encoder, image quality or image generation speed claim.

### SME2 and W4 decode opportunities

Apple Clang targeting `-mcpu=apple-m4` assembled FMOPA, SMOPA and BFMOPA. It rejected `bftmopa za0.s, {z0.h-z1.h}, z2.h, z20[0]` with “instruction requires: sme-tmop”. The host reported SME2, 64-byte maximum streaming vectors, F32F32, I8I32 and B16F32. Keep BFTMOPA out of the M4 dispatch table.

The [earlier live tests](MOONSHOT-MACOS-METAL-SME.md) already exercised custom FMOPA routers and SMOPA kernels. MiniCPM5 gained 7.2% in prefill. A single decode row fills only one of 16 FP32 rows, and even eight draft rows fill half. Test SMOPA on grouped verifier rows only when they share weights. Include packing, per-group scales and worker synchronization. Expanding streamed W4 to BF16 would quadruple the raw weight traffic before metadata.

For Metal, prioritize a resident W4 expert path that groups routed rows, unpacks in registers and combines outputs in one submission. The prior synchronous Q4_K test took 3.914 ms against 2.052 ms on one CPU worker, and forced Metal reduced MiniCPM5 decode from 127.84 to 106.42 tok/s. Qwen4 uses a separate CPU engine, so it needs its own integration and timing. Require same-backend strict replay, full-logit checks and sustained decode gains before changing defaults.

## Original live Qwen4 DFlash2 on the M4 Pro

[Preview build 44bb78f](https://github.com/oxstack/oxe/commit/44bb78f6fa85504a052c4bcc5307ba16a59e22f8) · 48 GiB · Qwen4-35B-A3B UD-Q4_K_S · DFlash2 BF16 GGUF · [requests, timings and SHA-256 values](V072-APPLE-ANE-SCOUT.json)

**Keep the default Q4_K CPU draft for speed.** With `OXE_DFLASH2_QUANT=bf16`, setting `OXE_ANE=auto` cut request time by 15.3% and raised decode throughput by 18.6% over CPU BF16. The ANE path added 0.64 GiB peak RSS and 4.31 s to readiness, so these five requests alone did not recover startup cost. It also changed proposal precision and acceptance, from 257 to 389 accepted draft tokens. This comparison measures the whole configuration.

Forcing W8 feed-forward blocks with `OXE_ANE=1` on the default draft increased wall time by 12.3%. The standalone Metal comparisons below use a different baseline from the deployed CPU draft. ANE routing remains off by default.

| Draft | Five requests | Decode tok/s | Ready | Peak RSS | Idle CPU |
|---|---:|---:|---:|---:|---:|
| Plain | 21.734 s | 31.34 | 5.54 s | 19.93 GiB | 0.0% |
| CPU Q4_K | 10.564 s | 68.43 | 5.24 s | 21.15 GiB | 0.0% |
| W8 ANE | 11.866 s | 60.67 | 9.26 s | 21.34 GiB | 0.0% |
| CPU BF16 | 13.896 s | 50.80 | 3.70 s | 21.72 GiB | 0.0% |
| FP16 ANE | 11.764 s | 60.28 | 8.01 s | 22.36 GiB | 0.0% |

The five timed chat requests had 44, 37, 38, 60 and 39 prompt tokens. Each generated 128 tokens including reasoning. Wall time sums the five loopback HTTP requests, including prompt processing. Decode rate divides 640 tokens by total server decode time. Each configuration ran in a fresh process with all 40 expert layers prewarmed. The separate ready time includes startup and prewarming, polled every 300 ms. Each process handled one warm-up before timing and a replay of the first measured prompt afterward. Every request disabled prompt caching. The normal speculative history mechanisms stayed enabled.

All 28 speculative assistant messages matched their plain counterparts, including warm-up and replay. SHA-256 covers compact, key-sorted UTF-8 JSON of the complete message including reasoning. All 35 responses reported strict mode and zero cached prompt tokens. This checks greedy response parity on the same CPU target. It does not measure logit error, sampled distributions or cross-mode KV isolation.

The in-memory MIL graph covers gate, up, SiLU, multiplication and down in each of five eight-row feed-forward blocks. The server checked ANE preference for all 15 convolutions and logged successful predictions on all five layers in both ANE runs. Core ML controls execution. We did not collect hardware counters. Smaller blocks, attention, draft head and target verification stayed on the existing paths. This original build did not route image inference.

We used Rust 1.100.1, release optimization with LTO and debug info disabled and eight codegen units, the Flash server and the pinned macOS ggml libraries. Each server used a 4096-token context, 1024-token microbatch, one active sequence, CPU target prefill and at most seven draft tokens. Peak RSS is Darwin `wait4` maximum resident size for the whole process through shutdown. Idle CPU comes from the change in `ps -o time=` over five seconds after three seconds settling, at 0.01 s resolution. The JSON records the run order and raw observations. This is a single pass per configuration, so small differences can reflect system load.

## Standalone projection scout

**Prototype independent dense projections first.** At M1024 the Qwen3 4096→12288 W8 projection took 8.887 ms with Core ML CPUAndNeuralEngine, 18.269 ms with Metal V3 and 81.377 ms with Core ML CPUOnly. For klein's 12288→3072 W8 output projection Metal won, 13.945 vs 25.303 ms. Keep a per-shape decision.

- **Dispatch and load.** A small 8×64×64 prediction cost 89.2 µs FP16 and 108.2 µs W8 on CPUAndNeuralEngine, including useful work and output handling. The median model compile took 57.7 ms for draft cases and 135.4 ms for dense ones. Across 78 non-control cases the median load was 207.4 ms for All, 2.74 ms for CPUAndNeuralEngine loaded afterward and 257.2 ms for in-memory CPUAndNeuralEngine loaded last. This order confounds setup costs with cache reuse. The in-memory route's median per-shape warm latency ratio to compiled CPUAndNeuralEngine was 1.036× on drafts and 1.006× on dense cases. Prepare outside the request path.
- **Draft scope.** Five consecutive 2048→2048 projections at M8 took 496 µs FP16 or 254 µs W8 in one call. A single 2048→6144 DFlash2 projection took 309 / 318 µs and a 2048→8192 DSpark projection took 1294 / 684 µs. A full five-layer draft under 2 ms remains unproven.
- **Concurrency.** Median paired speedup over interleaved serial controls was 1.49× for draft cases and 1.66× for dense cases. For each pair, the lower bound on overlapping host-call time as a percentage of the shorter call is 100 × max(0, (a + g − span) / min(a,g)), using the two concurrent call durations. Median across repetitions then shapes was 98.45% for draft and 99.75% for dense. This includes waiting. It cannot establish simultaneous hardware occupancy or zero contention. At M128 3072→3072 FP16, paired Metal latency rose 34.3% and Core ML rose 5.8%, leaving only 1.02× speedup. Median dense worker deltas were −4.86% Metal and −0.56% Core ML. Short samples, frequency changes and background work can move both baselines. No competing dual-GPU queue control or power trace was recorded.
- **Placement and accuracy.** All 80 cases preferred the Neural Engine on every layer of all three ANE-capable configurations. CPUOnly always preferred CPU. These are scheduler preferences. No hardware counters confirmed individual executions. Maximum relative L2 against FP32 was 0.001689 for the ANE-capable paths, 0.000417 for Metal and 0.000210 for CPU. Process peak RSS was 2644.5 MiB including model construction, compilation, references and all frameworks. This is a lab harness footprint, unsuitable as a resident allocation estimate.

## Measurements

Each standalone cell gives **median µs / effective trillion operations per second** (2 × M × K × O × stages, FP16 equivalent TFLOP/s). The tiny dispatch control shows µs only. W is weight bits. All and CPU+ANE use compiled Core ML models. Memory uses CPU+ANE from specification bytes. The last three columns use separate interleaved controls. Saved measures the fraction of the shorter **solo** time removed by pairing, so noisy estimates can exceed 100%. See methods below.

Draft widths follow [the draft fixtures](../../crates/model/src/dflash_npu.rs), with extra square and query-width probes. Dense rows cover [Qwen3-4B](../../crates/qwen3-te/src/config.rs) and [S2-Pro](../../crates/audio-realtime/src/s2.rs) 2560→9728, [klein](../../crates/image-dit/src/types.rs) 3072-wide and 12288→3072, [Qwen3-VL-8B](../../crates/qwen3-te/src/lib.rs) 4096→12288 and [Ideogram 4.6](../../crates/image-dit/src/ideogram46.rs) 4608→12288.

### Dispatch control

| M × K × O | W | CPU | All | Memory | CPU+ANE | Metal | Pair µs | Saved | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8×64×64 | 16 | 25.4 | 113.1 | 117.1 | 89.2 | 131.2 | 124 | 97.4% | 1.84× |
| 8×64×64 | 8 | 24.2 | 102.8 | 104.3 | 108.2 | 104.3 | 118 | 108.8% | 2.00× |

### Draft projections

| M × K × O | W | CPU | All | Memory | CPU+ANE | Metal | Pair µs | Saved | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8×2048×2048 | 16 | 206 / 0.33 | 170 / 0.39 | 189 / 0.36 | 180 / 0.37 | 728 / 0.09 | 721 | 100.9% | 1.27× |
| 8×2048×2048 | 8 | 186 / 0.36 | 139 / 0.48 | 157 / 0.43 | 127 / 0.53 | 472 / 0.14 | 459 | 104.5% | 1.31× |
| 8×2048×4096 | 16 | 304 / 0.44 | 702 / 0.19 | 697 / 0.19 | 705 / 0.19 | 1138 / 0.12 | 1143 | 99.5% | 1.62× |
| 8×2048×4096 | 8 | 282 / 0.48 | 174 / 0.77 | 257 / 0.52 | 168 / 0.80 | 482 / 0.28 | 468 | 102.2% | 1.38× |
| 8×2048×6144 | 16 | 482 / 0.42 | 388 / 0.52 | 307 / 0.66 | 309 / 0.65 | 646 / 0.31 | 1528 | 104.8% | 1.26× |
| 8×2048×6144 | 8 | 540 / 0.37 | 339 / 0.59 | 215 / 0.94 | 318 / 0.63 | 585 / 0.34 | 578 | 105.5% | 1.37× |
| 8×2048×8192 | 16 | 580 / 0.46 | 1310 / 0.20 | 1333 / 0.20 | 1294 / 0.21 | 834 / 0.32 | 1997 | 99.8% | 1.68× |
| 8×2048×8192 | 8 | 612 / 0.44 | 711 / 0.38 | 713 / 0.38 | 684 / 0.39 | 772 / 0.35 | 738 | 102.7% | 1.95× |
| 8×4096×4096 | 16 | 586 / 0.46 | 1001 / 0.27 | 996 / 0.27 | 980 / 0.27 | 872 / 0.31 | 987 | 100.2% | 1.57× |
| 8×4096×4096 | 8 | 604 / 0.44 | 573 / 0.47 | 577 / 0.47 | 579 / 0.46 | 882 / 0.30 | 903 | 93.1% | 1.60× |
| 8×2048×2048 (5 stages) | 16 | 912 / 0.37 | 582 / 0.58 | 592 / 0.57 | 496 / 0.68 | 1123 / 0.30 | 1197 | 105.5% | 1.49× |
| 8×2048×2048 (5 stages) | 8 | 878 / 0.38 | 482 / 0.70 | 284 / 1.18 | 254 / 1.32 | 818 / 0.41 | 738 | 96.5% | 1.38× |
| 16×2048×2048 | 16 | 200 / 0.67 | 211 / 0.64 | 206 / 0.65 | 179 / 0.75 | 740 / 0.18 | 714 | 108.0% | 1.28× |
| 16×2048×2048 | 8 | 172 / 0.78 | 179 / 0.75 | 152 / 0.88 | 188 / 0.72 | 763 / 0.18 | 757 | 104.0% | 1.24× |
| 16×2048×4096 | 16 | 309 / 0.87 | 710 / 0.38 | 705 / 0.38 | 729 / 0.37 | 1149 / 0.23 | 1124 | 102.2% | 1.65× |
| 16×2048×4096 | 8 | 300 / 0.90 | 192 / 1.40 | 200 / 1.34 | 175 / 1.54 | 515 / 0.52 | 1153 | 109.7% | 1.17× |
| 16×2048×6144 | 16 | 497 / 0.81 | 323 / 1.25 | 324 / 1.24 | 326 / 1.23 | 1555 / 0.26 | 1532 | 103.5% | 1.25× |
| 16×2048×6144 | 8 | 454 / 0.89 | 358 / 1.13 | 341 / 1.18 | 230 / 1.75 | 673 / 0.60 | 627 | 83.4% | 1.28× |
| 16×2048×8192 | 16 | 606 / 0.89 | 1289 / 0.42 | 1301 / 0.41 | 1261 / 0.43 | 822 / 0.65 | 1976 | 100.6% | 1.67× |
| 16×2048×8192 | 8 | 636 / 0.84 | 728 / 0.74 | 749 / 0.72 | 719 / 0.75 | 842 / 0.64 | 2025 | 102.1% | 1.40× |
| 16×4096×4096 | 16 | 580 / 0.93 | 1029 / 0.52 | 1023 / 0.52 | 1012 / 0.53 | 871 / 0.62 | 2090 | 103.5% | 1.51× |
| 16×4096×4096 | 8 | 585 / 0.92 | 597 / 0.90 | 577 / 0.93 | 567 / 0.95 | 894 / 0.60 | 846 | 89.9% | 1.61× |
| 16×2048×2048 (5 stages) | 16 | 864 / 0.78 | 499 / 1.34 | 523 / 1.28 | 508 / 1.32 | 1131 / 0.59 | 1166 | 110.8% | 1.49× |
| 16×2048×2048 (5 stages) | 8 | 877 / 0.77 | 289 / 2.32 | 491 / 1.37 | 279 / 2.41 | 1169 / 0.57 | 1168 | 95.3% | 1.25× |
| 32×2048×2048 | 16 | 204 / 1.32 | 223 / 1.20 | 213 / 1.26 | 195 / 1.38 | 708 / 0.38 | 718 | 101.3% | 1.29× |
| 32×2048×2048 | 8 | 201 / 1.34 | 171 / 1.57 | 191 / 1.40 | 192 / 1.40 | 749 / 0.36 | 745 | 100.2% | 1.23× |
| 32×2048×4096 | 16 | 379 / 1.42 | 742 / 0.72 | 723 / 0.74 | 750 / 0.72 | 665 / 0.81 | 1132 | 99.0% | 1.66× |
| 32×2048×4096 | 8 | 355 / 1.51 | 234 / 2.30 | 214 / 2.51 | 203 / 2.64 | 1178 / 0.46 | 1158 | 98.2% | 1.18× |
| 32×2048×6144 | 16 | 500 / 1.61 | 353 / 2.28 | 350 / 2.30 | 333 / 2.42 | 653 / 1.23 | 1537 | 102.4% | 1.26× |
| 32×2048×6144 | 8 | 492 / 1.64 | 236 / 3.41 | 242 / 3.33 | 231 / 3.49 | 678 / 1.19 | 569 | 102.4% | 1.42× |
| 32×2048×8192 | 16 | 662 / 1.62 | 1310 / 0.82 | 1294 / 0.83 | 1300 / 0.83 | 824 / 1.30 | 1985 | 55.8% | 1.37× |
| 32×2048×8192 | 8 | 657 / 1.64 | 728 / 1.48 | 726 / 1.48 | 726 / 1.48 | 840 / 1.28 | 1278 | 198.9% | 2.23× |
| 32×4096×4096 | 16 | 620 / 1.73 | 1040 / 1.03 | 1214 / 0.88 | 1032 / 1.04 | 874 / 1.23 | 2127 | 101.9% | 1.52× |
| 32×4096×4096 | 8 | 654 / 1.64 | 631 / 1.70 | 604 / 1.78 | 604 / 1.78 | 886 / 1.21 | 875 | 101.6% | 1.70× |
| 32×2048×2048 (5 stages) | 16 | 933 / 1.44 | 503 / 2.67 | 530 / 2.53 | 523 / 2.56 | 826 / 1.63 | 813 | 101.6% | 1.66× |
| 32×2048×2048 (5 stages) | 8 | 899 / 1.49 | 284 / 4.73 | 482 / 2.78 | 294 / 4.56 | 896 / 1.50 | 847 | 99.7% | 1.35× |
| 64×2048×2048 | 16 | 349 / 1.54 | 261 / 2.06 | 246 / 2.19 | 225 / 2.39 | 762 / 0.70 | 743 | 100.5% | 1.32× |
| 64×2048×2048 | 8 | 314 / 1.71 | 230 / 2.34 | 228 / 2.36 | 232 / 2.32 | 781 / 0.69 | 282 | 102.8% | 1.68× |
| 64×2048×4096 | 16 | 763 / 1.41 | 757 / 1.42 | 1064 / 1.01 | 783 / 1.37 | 1181 / 0.91 | 789 | 97.8% | 1.42× |
| 64×2048×4096 | 8 | 580 / 1.85 | 319 / 3.37 | 305 / 3.52 | 227 / 4.73 | 1229 / 0.87 | 331 | 99.1% | 1.70× |
| 64×2048×6144 | 16 | 845 / 1.91 | 382 / 4.21 | 452 / 3.56 | 359 / 4.49 | 1626 / 0.99 | 713 | 100.0% | 1.51× |
| 64×2048×6144 | 8 | 800 / 2.01 | 378 / 4.26 | 271 / 5.94 | 377 / 4.28 | 1631 / 0.99 | 416 | 104.0% | 1.68× |
| 64×2048×8192 | 16 | 1080 / 1.99 | 1355 / 1.58 | 1362 / 1.58 | 1341 / 1.60 | 689 / 3.12 | 1359 | 101.2% | 1.51× |
| 64×2048×8192 | 8 | 1104 / 1.94 | 760 / 2.82 | 772 / 2.78 | 742 / 2.89 | 750 / 2.86 | 750 | 99.6% | 1.72× |
| 64×4096×4096 | 16 | 1046 / 2.05 | 1123 / 1.91 | 1118 / 1.92 | 1107 / 1.94 | 851 / 2.52 | 1119 | 97.8% | 1.52× |
| 64×4096×4096 | 8 | 1069 / 2.01 | 686 / 3.13 | 735 / 2.92 | 675 / 3.18 | 950 / 2.26 | 663 | 101.2% | 1.89× |
| 64×2048×2048 (5 stages) | 16 | 1323 / 2.03 | 655 / 4.10 | 711 / 3.77 | 567 / 4.73 | 1306 / 2.06 | 965 | 101.3% | 1.61× |
| 64×2048×2048 (5 stages) | 8 | 1347 / 1.99 | 322 / 8.33 | 334 / 8.03 | 329 / 8.15 | 1282 / 2.09 | 1247 | 103.8% | 1.31× |

### Dense projections

| M × K × O | W | CPU | All | Memory | CPU+ANE | Metal | Pair µs | Saved | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128×2560×9728 | 16 | 2885 / 2.21 | 689 / 9.25 | 685 / 9.31 | 664 / 9.61 | 1340 / 4.76 | 1253 | 100.1% | 1.58× |
| 128×2560×9728 | 8 | 2901 / 2.20 | 643 / 9.91 | 625 / 10.20 | 652 / 9.78 | 1315 / 4.85 | 1861 | 107.0% | 1.40× |
| 128×3072×3072 | 16 | 1071 / 2.26 | 465 / 5.20 | 473 / 5.10 | 452 / 5.34 | 900 / 2.68 | 1872 | 7.2% | 1.02× |
| 128×3072×3072 | 8 | 1176 / 2.06 | 447 / 5.40 | 446 / 5.42 | 441 / 5.48 | 597 / 4.05 | 879 | 96.8% | 1.49× |
| 128×12288×3072 | 16 | 4670 / 2.07 | 2125 / 4.55 | 2120 / 4.56 | 2139 / 4.52 | 2033 / 4.75 | 2141 | 113.0% | 2.13× |
| 128×12288×3072 | 8 | 4534 / 2.13 | 1963 / 4.92 | 1972 / 4.90 | 1976 / 4.89 | 2130 / 4.54 | 2052 | 120.3% | 2.17× |
| 128×4096×12288 | 16 | 5691 / 2.26 | 2930 / 4.40 | 2933 / 4.39 | 3062 / 4.21 | 2471 / 5.21 | 3594 | 99.3% | 1.80× |
| 128×4096×12288 | 8 | 5501 / 2.34 | 2417 / 5.33 | 2406 / 5.36 | 2388 / 5.40 | 2470 / 5.22 | 2499 | 117.1% | 2.14× |
| 128×4608×12288 | 16 | 6085 / 2.38 | 1310 / 11.06 | 1279 / 11.33 | 1284 / 11.29 | 2744 / 5.28 | 2727 | 128.4% | 1.69× |
| 128×4608×12288 | 8 | 6077 / 2.39 | 1202 / 12.05 | 1209 / 11.99 | 1185 / 12.23 | 2794 / 5.19 | 2772 | 99.6% | 1.48× |
| 512×2560×9728 | 16 | 9993 / 2.55 | 3228 / 7.90 | 3280 / 7.77 | 3201 / 7.97 | 4583 / 5.56 | 4524 | 113.3% | 1.84× |
| 512×2560×9728 | 8 | 10006 / 2.55 | 2549 / 10.00 | 2515 / 10.14 | 2520 / 10.12 | 4647 / 5.49 | 4675 | 115.6% | 1.63× |
| 512×3072×3072 | 16 | 3870 / 2.50 | 2095 / 4.61 | 2104 / 4.59 | 2059 / 4.69 | 1912 / 5.05 | 2919 | 120.6% | 1.89× |
| 512×3072×3072 | 8 | 3970 / 2.43 | 1763 / 5.48 | 2063 / 4.69 | 1609 / 6.01 | 1900 / 5.09 | 2726 | 119.1% | 1.81× |
| 512×12288×3072 | 16 | 37004 / 1.04 | 22518 / 1.72 | 22226 / 1.74 | 22375 / 1.73 | 7030 / 5.50 | 22095 | 103.0% | 1.35× |
| 512×12288×3072 | 8 | 34360 / 1.12 | 12807 / 3.02 | 12921 / 2.99 | 12828 / 3.01 | 7224 / 5.35 | 12826 | 100.6% | 1.60× |
| 512×4096×12288 | 16 | 18415 / 2.80 | 8053 / 6.40 | 8033 / 6.42 | 8083 / 6.38 | 8986 / 5.74 | 9040 | 105.2% | 1.95× |
| 512×4096×12288 | 8 | 18426 / 2.80 | 4609 / 11.18 | 4688 / 10.99 | 4671 / 11.03 | 9211 / 5.60 | 9268 | 109.8% | 1.55× |
| 512×4608×12288 | 16 | 20953 / 2.77 | 11425 / 5.08 | 11490 / 5.05 | 11547 / 5.02 | 10139 / 5.72 | 11361 | 100.9% | 1.94× |
| 512×4608×12288 | 8 | 20594 / 2.82 | 5754 / 10.08 | 5811 / 9.98 | 5678 / 10.21 | 10414 / 5.57 | 10388 | 106.8% | 1.61× |
| 1024×2560×9728 | 16 | 19123 / 2.67 | 6038 / 8.45 | 5997 / 8.50 | 6048 / 8.43 | 8923 / 5.72 | 8933 | 107.7% | 1.71× |
| 1024×2560×9728 | 8 | 26121 / 1.95 | 4789 / 10.65 | 4798 / 10.63 | 4763 / 10.71 | 9151 / 5.57 | 9161 | 109.4% | 1.57× |
| 1024×3072×3072 | 16 | 11251 / 1.72 | 3892 / 4.97 | 3919 / 4.93 | 3857 / 5.01 | 3559 / 5.43 | 3836 | 104.4% | 2.07× |
| 1024×3072×3072 | 8 | 11292 / 1.71 | 3072 / 6.29 | 3076 / 6.28 | 3035 / 6.37 | 3644 / 5.30 | 3627 | 114.2% | 1.98× |
| 1024×12288×3072 | 16 | 94892 / 0.81 | 43738 / 1.77 | 44280 / 1.75 | 43764 / 1.77 | 13644 / 5.67 | 43486 | 101.4% | 1.53× |
| 1024×12288×3072 | 8 | 95441 / 0.81 | 25250 / 3.06 | 25137 / 3.08 | 25303 / 3.06 | 13945 / 5.54 | 24975 | 102.5% | 1.59× |
| 1024×4096×12288 | 16 | 80673 / 1.28 | 15471 / 6.66 | 15304 / 6.74 | 15571 / 6.62 | 17818 / 5.79 | 17839 | 103.0% | 1.89× |
| 1024×4096×12288 | 8 | 81377 / 1.27 | 8925 / 11.55 | 8894 / 11.59 | 8887 / 11.60 | 18269 / 5.64 | 18280 | 105.0% | 1.52× |
| 1024×4608×12288 | 16 | 102432 / 1.13 | 22011 / 5.27 | 21832 / 5.31 | 22058 / 5.26 | 20038 / 5.79 | 21642 | 101.4% | 1.96× |
| 1024×4608×12288 | 8 | 109956 / 1.05 | 10932 / 10.61 | 11060 / 10.49 | 10932 / 10.61 | 20553 / 5.64 | 20576 | 103.9% | 1.56× |

## Reproduce on Apple Silicon

Run `examples/ane_probe/run.sh > results.json` from the checkout. The build uses xcrun and Apple Clang with a macOS 15 deployment target. The executable reads the repository shaders at runtime and links only system libraries. It requires no model, Python, Homebrew package, developer service, entitlement or private framework. The script builds a temporary binary and removes it on exit. Allow several GiB for the largest transient model and compiler allocations. Only the OS above was tested.

- The Objective-C++ [probe](../../examples/ane_probe/probe.mm) emits a small subset of the [Core ML specification](https://github.com/apple/coremltools/tree/main/mlmodel/format) directly. One exact-shape NCHW 1×1 convolution implements a dense projection. The five-stage test uses independent weights and one prediction. It omits context injection, attention, normalization, residuals, SwiGLU, sampling and the vocabulary head described in [dflash.rs](../../crates/model/src/dflash.rs). The weights and inputs come from MT19937 seed 42. No checkpoint or end-to-end inference was timed.
- Both formats encode identical values. FP16 stores the exact weights. W8 stores signed values from −127 to 127 scaled by 1/4096, offset by 128 for Core ML affine encoding. Inputs are FP16. Metal uses the repository's packed Q8_0 blocks or tiled half weights with float input/output, half matrix operands and FP32 accumulation. W8 measures weight compression with floating activations. Neither Core ML placement nor speed establishes native INT8 multiply or W8A8 TOPS.
- The CPU control is Core ML CPUOnly. The GPU runs the existing [resident panel16 and panel8](../../crates/kernels-sys/csrc/apple_matrix.metal) kernels and [matrix_verify](../../crates/metal/src/verify.metal) for M8 Q8. FP16 rounds the output allocation up to 64 rows and uses the ordinary panel even for M8. A chain uses one command buffer. These timings include encoding, submission and completion. The CPU and Core ML paths include synchronous prediction and output retrieval. All paths exclude input conversion, packing, weight generation and validation.
- The program compiles one temporary model per configuration. It loads CPUOnly, All and CPUAndNeuralEngine in order, then loads the same specification through an in-memory [MLModelAsset](https://developer.apple.com/documentation/coreml/mlmodelasset). The asset path avoids an explicit model file when used alone. Framework caches may benefit later loads. Compilation, load and first call are separate observations, never summed as a guaranteed cold launch. Reusing the model tests warm dispatch. It cannot distinguish on-chip weight residency from system caches or DRAM reads.
- Each solo median follows three warmups including the recorded first call. Compare all outputs against FP32 Accelerate SGEMM with a relative L2 limit of 0.01. This is a numerical smoke test. Strict generation still requires same-backend plain vs speculative token parity, independent logits and KL, replay and cache isolation.
- The overlap test runs the same shape with independent data buffers on two user-initiated threads. Each round alternates the order of a serial control and a concurrent pair. Both use the same workers and resident resources. Discard six rounds, retain eleven. Let A and G be the medians of the interleaved solo CPUAndNeuralEngine and Metal durations, and P the median concurrent span including thread wakeup and join at the completion semaphore. Saved is 100 × (A + G − P) / min(A,G). Speedup is (A + G) / P. Values outside 0–100% expose timing drift or overhead. Per-worker deltas compare paired and interleaved solo medians. Separate standalone timings in the tables can differ from these controls.

## Original scout proposal

Start with a **bounded, opt-in projection executor** in `crates/oxe-ane`. Keep the public Rust interface independent of both OS handles and model formats.

1. Query capabilities for device, supported formats, layout, dimensions, alignment, resident byte budget and queue depth. Prepare immutable weights once per model digest, shape bucket, backend, OS/driver version, precision and layout. Charge packed copies, compilation scratch, input/output buffers and in-flight jobs against a caller budget. Evict only idle entries.
2. Have `prepare` return a backend-owned executable. Submit borrowed, validated views and return a completion handle that retains all resources until completion. Start with one job per device. On macOS keep an Objective-C++ owner for MLModel and reusable input storage behind a narrow C ABI. For Linux let omarchy-ane own DRM allocations, mappings and fences behind the same contract. Negotiate each capability independently. Neither compiled binaries nor persistent KV should cross backend boundaries.
3. Use CPUAndNeuralEngine for concurrent Metal work. Check the [compute plan](https://developer.apple.com/documentation/coreml/mlcomputeplan) at preparation and reject unwanted placement. Require device traces, sustained mixed-load repeats, memory limits, real weights and a full draft benchmark before enabling routing. Prefer an independent dense job where both workers have useful work ready. Target verification still depends on draft completion.
4. On failure use the existing CPU or Metal path. Keep speculative proposals separate from verified target KV. Preserve strict prefill, target verification, sampled rejection and taint boundaries. The standalone probe runs outside the engine. The live integration above adds opt-in draft execution.

The [private AppleNeuralEngine experiment](https://github.com/maderix/ANE) illustrates direct MIL and surface binding. It could remove prediction wrapper costs, but this scout has no private-API latency measurement. Its selectors and compiler behavior lack a public compatibility contract. Signing cannot guarantee future availability or entitlement access, and [App Review guideline 2.5.1](https://developer.apple.com/app-store/review/guidelines/#software-requirements) requires public APIs. Keep private experiments out of shipped binaries. The public in-memory route here consumes serialized neural networks. A future ML Program can supply weight blobs via MLModelAsset. This probe does not parse textual MIL.
