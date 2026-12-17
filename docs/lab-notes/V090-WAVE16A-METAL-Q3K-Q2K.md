# Wave 16A · Qwen4 GSQ-RCO Q3_K_XXS on Apple M4 Pro

Metal steps reached **75.39 tok/s on code** and **144.65 tok/s on warm edit** with strict native MTP. Median peak process RSS was **15.30 GiB**. The 9.82 GiB resident expert arena is only part of that total.

This [preview build](https://github.com/oxstack/oxe/commit/f9b4375c35d217572d23253935f5f2767b3c410c) used the verified 14,460,526,880-byte first shard with the local UD-Q4_K_S IQ4_NL table, as in the [X Elite test](V090-XELITE-Q3K-XXS-REBENCH.md). The published BF16 table received a header check only. These runs do not establish a 20–30% speedup over UD-Q4_K_S.

## Interleaved medians

Both arms used automatic prefill. The CPU arm set `OXE_METAL_QWEN_STEP=0`. The Metal arm left it unset. Rates are whole-prompt tok/s for 4K and 16K and sustained decode tok/s elsewhere. Wall times include generation and local HTTP overhead. Only the second edit reused prompt KV.

| Request, input → output | CPU tok/s | Metal tok/s | CPU wall ms | Metal wall ms |
|---|---:|---:|---:|---:|
| 4K 4,096 → 64 | 651.98 | 651.32 | 7,555.9 | 7,539.2 |
| 16K 16,384 → 64 | 274.89 | 276.25 | 61,010.9 | 60,662.9 |
| Prose 44 → 128 | 47.17 | 62.31 | 3,024.0 | 2,352.5 |
| Code 53 → 160 | 49.56 | 75.39 | 3,587.7 | 2,463.4 |
| Cold edit 985 → 192 | 79.27 | 114.07 | 4,181.6 | 3,361.7 |
| Warm edit 985 cached → 192 | 87.40 | 144.65 | 2,200.0 | 1,330.0 |
| Sampled 44 → 48 | 49.41 | 68.22 | 1,271.4 | 993.9 |

Metal improved all five sustained decode medians. Wall time fell by 0.22% at 4K and 0.57% at 16K. The individual prompt timings overlap.

At 16K the resident chain processed the initial 4,096 rows. Subsequent chunks followed the existing continuation policy. The 4K prompt and cold edit each used a single 40-layer Metal chain. Host embedding gathers, the final prefill head and MTP drafting still use host code.

Median process peaks were 15.26 GiB for CPU steps and 15.30 GiB for Metal steps. Median idle CPU was 0.00% and 0.00%, respectively. Maximum combined queue, render and tokenize time was 0.577 and 0.198 ms on pretokenized nonstreaming requests. This excludes chat rendering, proxy and SSE costs.

## Strict verification

Each arm matched its own plain oracle on **18/18 greedy and 3/3 sampled requests** by SHA-256 of little-endian token IDs. Seeded agreement covers this schedule and seed only. Both XXS and UD-Q4_K_S passed all four resident tests, including idle and hibernation, parked KV, quiet prompt replay and rejection with full logits through width 25.

The [teacher-forcing procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) used a 5,548-token prompt, 64 positions and all 248,320 logits per position. All values were finite. The FP32 reference used dequantized projections and FP32 KV. [llama.cpp Metal](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. Mean KL is in nats with the reference first.

| Reference → candidate | Top-1 matches | Mean KL |
|---|---:|---:|
| FP32 → llama.cpp Metal | 64/64 | 0.001975 |
| FP32 → oxe CPU | 63/64 | 0.005519 |
| FP32 → oxe Metal | 64/64 | 0.001431 |
| llama.cpp Metal → oxe CPU | 63/64 | 0.005308 |
| llama.cpp Metal → oxe Metal | 64/64 | 0.001266 |

## What the GGUFs contain

The [tensor inventory and measurements](V090-WAVE16A-METAL-Q3K-Q2K.json) separate the 40 target layers from the optional MTP block. Counts refer to stored tensors before splitting combined projections. The filenames alone cannot determine eligibility.

| Header | Gate/up → down | Dense differences and PLE |
|---|---|---|
| [GSQ-RCO Q3_K_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/38e9fe264223145a2c0b52e77d569da0a1161e9f) | Q2_0 → Q2_K ×8, Q2_0 ×2, Q4_K ×1. Q2_K → Q2_K ×23, Q3_K ×5. Q3_K → Q3_K ×1. | Q5_K vocabulary head. BF16 token and catalog PLE tables. |
| GSQ-RCO Q3_K, same revision | Q2_0, Q2_K, Q3_K or Q5_K → Q2_0, Q2_K or Q3_K | Q6_K head, same dense types as XXS elsewhere. |
| [ggml-org Q2_K](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) | Q2_K → Q4_K throughout | Q8_0 head and PLE projections, BF16 FFN hyperconnections, IQ4_NL table. No MTP block. |
| [Unbound Q3_K_S](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/5602bf05badf05ff423cefbda65ce652deeab713) | Q3_K throughout | Q5_K/Q6_K/Q8_0 recurrent input, F32 beta/alpha, Q8_0 head, Q4_0 table. |
| Unbound Q3_K_M, same revision | Gate Q3_K/Q5_K, up Q3_K/Q4_K/Q5_K, down Q3_K/Q4_K/Q5_K | Q6_K/Q8_0 recurrent input, Q8_0 head, Q4_0 table. Some gate and up types differ. The sidecar loader rejects this combination. |

The last two are derivative examples. The three-shard Q2_K and the other Q3 models received header checks only. The GGUF reader requires the expected architecture and shapes. The Metal path requires all 40 compatible resident pools, compact Q8 KV, unified memory and at least 28 GiB recommended working set. This run cannot establish suitability for 16 or 24 GiB Macs.

On XXS, Q8_0 covers shared FFN, attention Q/O, combined recurrent QKV/Z, recurrent output and block hyperconnections. BF16 covers K/V, index projections, beta/alpha, the output hyperconnections and PLE key, value and convolution. Norms, routing, convolution state parameters and shared scaling use F32. The MTP block includes Q4_K. No backbone expert uses IQ4_NL.

## Layout and shader checks

The CPU sidecar stores gate, up and down consecutively. Raw Q2_0 uses 18 bytes per 64 values and raw Q2_K uses 84 per 256. Eight 110-byte Q3_K blocks become one 880-byte interleave with separate scale planes and signed X/Y/Z stripes. The shaders read those bytes directly. Each compact tile reuses weights for up to eight routes. The single-token fused Q5_K down path stays specific to Q5_K.

Run `bash crates/qwen4exp/tests/metal_step.sh` and `bash crates/qwen4exp/tests/metal_window.sh`. The low-bit fixtures compare 16 output channels at full K against double-precision sums from raw blocks. They use exactly representable inputs and scales, widths 1–25 and 1–min(width,8) routes. The prefill checks cover 1, 17, 33, 49 and 64 active rows. Maximum absolute gate/up error was 4.58e-10 or less for Q2_K and 2.65e-9 or less for Q3_K. Both down projections and the Q5_K head matched exactly on these fixtures. The diagnostic IQ4_NL shader checks both nibbles of each 18-byte block against the 16-entry table. Ordinary inference uses the existing bounded host gather. These checks cover the fixtures and do not establish a worst-case error bound.

## Reproduction

Use Apple M4 Pro with 16 GPU cores and 48 GiB on macOS 27.3. Build the pinned production ggml archives with OpenMP_ROOT unset, then build the locked Flash release server with Rust 1.99.0. Run the [Wave 15A protocol](V090-WAVE15A-METAL-7FOR7-SWEEP.md#reproduction) with [live.py](../../tools/lab/m4-night/live.py), including the sample in both plain controls. Use context 18,432, ubatch 2,048, compact Q8 KV, one sequence, eight threads each for decode and batch, KMP_BLOCKTIME=0, prewarm on and idle reprefill off. All 40 pools held 256/256 experts.

Render once from v0.5.18. Start fresh processes and cache directories for plain CPU, plain Metal, then CPU/Metal, Metal/CPU and CPU/Metal with depth-three MTP. Allow six seconds after readiness. Use temperature zero except for sampled prose at 0.6 and seed 42. Record wait4 peak RSS and process CPU over three seconds after settling for two. Filesystem cache and clocks were uncontrolled. No builds or tests ran during timing.
