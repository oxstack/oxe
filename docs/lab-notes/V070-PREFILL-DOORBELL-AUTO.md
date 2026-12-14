# v0.7.0 preview · prefill doorbell

Snapdragon X Elite 12c (X1E80100), 32 GiB, Linux aarch64, cma=2G.
14 December 2026. Base `4044d9420ec5a10f9694a496a9c8e0629466d929`.

## Default policy

Enable automatic dispatch for **MiniCPM5 MoE passes of 2,048–3,072 tokens**
and **partially resident Qwen4 passes of at least 1,024 tokens** with Q4_K
or IQ4_XS gates and Q5_K down projections. The limits apply to individual
passes. Qwen4 splits a 5,548-token prompt into 2,048, 2,048 and 1,452.
Other configurations retain FastRPC. Explicit `on` bypasses this policy.

The decision uses measured long-prompt throughput, combined decode and
exact greedy and logit hashes. These short runs cannot prove universally
unchanged decode latency. Some individual decode cases slowed down, including
cases that never enabled the stream in either arm.

- MiniCPM5 gained 7.70% at 2,129 tokens with a 5.72% combined decode gain.
  The pilot at 4,061 tokens lost throughput, so that width stays disabled.
- Nanbeige gained 7.94% on its summary but lost 0.32% on combined decode.
  This difference is small relative to run variation. The conservative
  decision is to leave the doorbell disabled by default.
- Qwen4 Q4_K_S gained 9.17% on the summary, with different expert residency
  by one slot. SSD traffic and scheduling can affect both rates. The memory
  planner never admitted all 256 experts for this quantization.
- Qwen4 IQ2_M reached 256/256 on all 40 layers. It lost 0.80% in prefill
  and failed the bitwise logit comparison. Its matching text alone is
  insufficient for strict acceptance.

## Dispatch

A stream-capable v73 session can submit a burst of eligible commands over a
16 KiB shared ring. The burst still needs a FastRPC call to enter the DSP.
The host reuses the mapping, drains asynchronous work, sends STOP to each
active stream and joins its host thread when the last prefill lease drops.
A mapping failure before dispatch leaves the session on ordinary FastRPC.
Older images use ordinary FastRPC throughout.

The attended `prefill_doorbell_scope` test ran eight single-ECHO batches
per phase over two prefill scopes. Both the unset variable and explicit
`auto` took one FastRPC call per burst inside each scope and eight outside.
`off` took eight throughout. Persistent `on` took at most one per phase.
The four-session emulation test covers nesting, short inputs, early return
and a simulated DSP error.

## Method

Built the release server with `--features flash-npu-device` against the
open-source FastRPC ABI. The Open-LLVM v73 DSP image SHA-256 was
`615e71fdc87febc924eccc0b1401637386df42d9f0d08f815225f094ab61ce1c`.
Each arm started a fresh server in a separate user scope with
`MemorySwapMax=0`, strict NPU startup, one sequence, greedy strict chat,
thinking disabled, draft depth seven and idle reprefill disabled.
The [v0.6.0 prompts](V060-X-ELITE-SHOWCASE.json) ran in the order shown,
skipping follow-ups. Only the repeated edit enabled prompt reuse.
Throughput uses new prompt tokens divided by prompt time and generated
tokens divided by predicted time. Combined decode divides total generated
tokens by total predicted time. All rates are tok/s.

MiniCPM5-15B-A2.5B Q4_K_M used DSpark. Nanbeige4.3-3B Q6_K used DFlash2
Q4_K_M. Both used 16,384 context and 4,096 ubatch. Qwen4-35B-A3B used
DFlash2 BF16 loaded as Q4_K, 8,192 context, 2,048 ubatch and two context
checkpoints. Both Qwen4 arms used glibc arena limit 2 and mmap threshold
131072 bytes to reduce retained startup allocations. Each Qwen4 request
waited for the prewarm completion log.

## Why the scope changed

The first build enabled streams from 128 tokens. Two fresh processes per
arm ran in off, auto, unset, off order. Pooling token counts and elapsed
times gave the results below. Rates on individual runs varied substantially.
For example, MiniCPM5 4K prefill changed by −8.94% in the first comparison
and +1.53% in reverse order.

| Pilot | Prefill off | Auto | Change | Decode off | Auto | Change |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 2,129 | 715.55 | 758.71 | +6.03% | 46.92 | 47.59 | +1.44% |
| MiniCPM5 4,061 | 682.47 | 654.65 | −4.08% | 37.66 | 43.58 | +15.71% |
| MiniCPM5 edit 983 | 713.48 | 641.80 | −10.05% | 69.43 | 61.53 | −11.39% |
| Nanbeige 2,414 | 424.12 | 423.86 | −0.06% | 26.49 | 26.66 | +0.62% |
| Nanbeige edit 1,066 | 385.64 | 409.88 | +6.29% | 50.48 | 50.72 | +0.47% |

Pilot combined decode moved from 71.18 to 70.03 on MiniCPM5 and 37.40 to
40.34 on Nanbeige. An exploratory Q4_K_S comparison at unequal expert residency
(213 versus 224) reached 190.79 versus 201.95 tok/s on 5,548 tokens.
It used zero checkpoints and recomputed the repeated edit. The process
used 0.200% versus 0.300% idle CPU. In a nine-second scheduler sample
the only active threads were the four I/O workers, each scheduled 89–91
times. They now sleep on the existing condition variable until work,
buffer unregistration or shutdown instead of waking every 100 ms.

## Candidate measurements before the final exclusions

Server SHA-256 `66be88d10db24e20af6464d58eef4478250a13be108792cf0980e137d21776c7`.
The candidate used a 2,048–3,072 token window for MiniCPM5 and Nanbeige
and a 1,024-token floor for Qwen4. The tables show the candidate even for
the two configurations subsequently excluded. MiniCPM5 4K, prose, Rust
and the edits used ordinary FastRPC in both arms when offloaded.

Q4_K_S ran once per arm in off then auto order. The other three ran
twice per arm in off, auto, unset, off order. Rows pool elapsed times.
The SHA-256 column shows the first twelve hex digits of each UTF-8
content digest. Full request and assistant message digests matched across
arms for all 21 cases. The five additional uncached prefill trials per
smaller model used one output token after the reverse-order chat sweep.

Idle CPU uses process user plus system ticks over ten seconds, relative
to one core, after three seconds settling. Zero means no tick recorded.
Each process exited cleanly after SIGTERM with zero swap peak. The
reserved CMA allocator returned to 506,640 available pages after every
timed run, recovering 100% of the initial availability.

### MiniCPM5

| Case | New / cached / out | Prefill off | Auto | Change | Decode off | Auto | Change | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Summary 2K | 2129 / 0 / 64 | 667.75 | 719.14 | +7.70% | 47.10 | 47.74 | +1.37% | 5cb5773fd3bb |
| Summary 4K | 4061 / 0 / 64 | 705.25 | 670.47 | -4.93% | 35.31 | 41.73 | +18.20% | 2cb185fbd5f9 |
| Prose | 32 / 0 / 128 | 203.87 | 201.48 | -1.17% | 61.28 | 64.31 | +4.95% | 8d6a3de8de5e |
| Rust LRU | 44 / 0 / 160 | 121.00 | 118.46 | -2.10% | 63.57 | 65.00 | +2.25% | ac2edf1e4acc |
| Cold edit | 983 / 0 / 192 | 690.37 | 697.06 | +0.97% | 66.26 | 70.85 | +6.92% | dddce8f9d5d9 |
| Warm edit | 0 / 983 / 192 | — | — | — | 180.75 | 180.14 | -0.34% | dddce8f9d5d9 |
| Combined | | | | | 68.16 | 72.06 | +5.72% | |

Off idle CPU was 0.000% and 0.000%. Peak RSS was 12491.9 MiB and 12507.2 MiB.

Auto idle CPU was 0.000% and 0.000%. Peak RSS was 12492.1 MiB and 12508.7 MiB.

Off repeated prefill ran at 742.3, 734.0, 834.2, 751.6, 835.1 tok/s (pooled 776.84).

Auto repeated prefill ran at 861.8, 775.7, 867.6, 783.8, 853.4 tok/s (pooled 826.47).

### Nanbeige

| Case | New / cached / out | Prefill off | Auto | Change | Decode off | Auto | Change | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Summary 2K | 2414 / 0 / 64 | 390.23 | 421.20 | +7.94% | 26.39 | 27.14 | +2.84% | 80c24e1a47f6 |
| Prose | 54 / 0 / 128 | 140.60 | 109.35 | -22.23% | 31.12 | 28.24 | -9.26% | a29abb89fb6c |
| Rust LRU | 65 / 0 / 160 | 98.03 | 100.05 | +2.05% | 26.50 | 27.26 | +2.85% | 58bf3ddad427 |
| Cold edit | 1066 / 0 / 192 | 461.62 | 458.45 | -0.69% | 47.66 | 47.05 | -1.29% | 35549a093daa |
| Warm edit | 0 / 1066 / 192 | — | — | — | 86.35 | 93.86 | +8.71% | 35549a093daa |
| Combined | | | | | 39.09 | 38.97 | -0.32% | |

Off idle CPU was 0.100% and 0.000%. Peak RSS was 7423.0 MiB and 7461.0 MiB.

Auto idle CPU was 0.000% and 0.000%. Peak RSS was 7440.0 MiB and 7423.2 MiB.

Off repeated prefill ran at 447.0, 453.6, 448.7, 445.3, 417.0 tok/s (pooled 441.92).

Auto repeated prefill ran at 451.5, 449.2, 433.9, 443.2, 443.7 tok/s (pooled 444.21).

### Qwen4 Q4_K_S

Prewarm completed with 223/256 and 222/256 experts per layer for off and auto, respectively.

| Case | New / cached / out | Prefill off | Auto | Change | Decode off | Auto | Change | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Summary 5.5K | 5548 / 0 / 64 | 192.65 | 210.31 | +9.17% | 12.26 | 21.10 | +72.19% | 7d188d1ec11c |
| Prose | 44 / 0 / 128 | 25.05 | 31.33 | +25.07% | 19.37 | 30.92 | +59.60% | 6ccc392f6095 |
| Rust LRU | 53 / 0 / 160 | 31.34 | 35.68 | +13.85% | 23.71 | 34.80 | +46.76% | 6f35905e3c42 |
| Cold edit | 985 / 0 / 192 | 160.69 | 184.00 | +14.50% | 35.71 | 30.91 | -13.42% | 2d574402d1d1 |
| Warm edit | 5 / 980 / 192 | 53.40 | 44.56 | -16.55% | 113.72 | 112.90 | -0.72% | 2d574402d1d1 |
| Combined | | | | | 28.70 | 37.40 | +30.29% | |

Off idle CPU was 0.000%. Peak RSS was 19728.6 MiB.

Auto idle CPU was 0.000%. Peak RSS was 19602.3 MiB.

### Qwen4 IQ2_M

Prewarm completed with 256/256 and 256/256 experts per layer for off and auto, respectively.

| Case | New / cached / out | Prefill off | Auto | Change | Decode off | Auto | Change | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Summary 5.5K | 5548 / 0 / 64 | 338.58 | 335.88 | -0.80% | 27.23 | 26.66 | -2.08% | b46414df4ea9 |
| Prose | 44 / 0 / 128 | 105.93 | 96.97 | -8.46% | 36.39 | 39.80 | +9.39% | 87a58b116fcc |
| Rust LRU | 53 / 0 / 160 | 74.29 | 81.26 | +9.39% | 46.81 | 45.68 | -2.43% | b252fc3c71ca |
| Cold edit | 985 / 0 / 192 | 289.84 | 306.61 | +5.79% | 115.03 | 109.22 | -5.05% | 2d574402d1d1 |
| Warm edit | 5 / 980 / 192 | 92.81 | 59.35 | -36.06% | 135.22 | 136.14 | +0.68% | 2d574402d1d1 |
| Combined | | | | | 59.47 | 59.90 | +0.72% | |

Off idle CPU was 0.000% and 0.000%. Peak RSS was 18691.1 MiB and 18679.3 MiB.

Auto idle CPU was 0.100% and 0.000%. Peak RSS was 18681.8 MiB and 18675.1 MiB.

## Final strict audit

The final server SHA-256 was
`fa5245bf276d4b14403c4c26693aa8cd97cbf2f710ede433d87bb8a9a54f6b6e`.
These separate runs set `OXE_TRIPLE_AUDIT=1` and limited the first summary
to 17 output tokens. Each digest covers the little-endian f32 bytes of 17
full-vocabulary target logit rows. Equal digests provide bitwise evidence
(0 ULP) for those rows only. The audit changes the generation path and
its rates are excluded from the performance comparisons.

| Model | Prompt | Vocab | Off / default prewarm | Idle CPU default | Matching logit SHA-256 |
|---|---:|---:|---|---:|---|
| MiniCPM5 | 2129 | 130560 | — | 0.000% | `c7fbe7a02d34d304621653dcdf699fa95586d17e37ebf38438619d01838c415f` |
| Nanbeige | 2414 | 166144 | — | 0.000% | `d86914cec28b5a7854aa416299c30ac2398922b78cf45e4267b7f34fd6d73a6b` |
| Qwen4 Q4_K_S | 5548 | 248320 | 216/256 / 220/256 | 0.000% | `3540d37f3decf15e9730207fc3c7c3fe4a947d282a49467528310dd71dd35ed6` |
| Qwen4 IQ2_M | 5548 | 248320 | 256/256 / 256/256 | 0.000% | `ea098c805dcbcf5aea9934a1cba09afa4dea97b621667492ca87fba38eae1c36` |

Before exclusion the IQ2_M audit at 256/256 returned
`ea098c805dcbcf5aea9934a1cba09afa4dea97b621667492ca87fba38eae1c36`
with off and
`c7ee2c76f8eb9ed102fb198293da62ca72effdf72c71fb492fdcec752af8cb83`
with auto. This observation alone cannot identify the cause. In the final
build IQ2_M and Nanbeige use FastRPC for both arms. The default arm tests
automatic dispatch on MiniCPM5 and streamed Q4_K_S.
