# V011-TRINITY-1 on Snapdragon X Elite

Physical engineering trials from `00cbddd2` on Linux, 12 Oryon cores in three four-core L2 groups, Hexagon v73. These are component measurements. They do not establish model throughput or a new default.

## Protocol

Each service used `OXN_ATTENDED=1`, MemoryMax 26 GiB, MemorySwapMax 0 and disabled SIGKILL escalation. For component probes the process returned normally and closed FastRPC before the supervisor received SIGTERM. This exercises clean close, without testing an asynchronous signal during DMA. Each completed component service below recorded 0 B in memory.swap.peak and 506,640 available reserved CMA pages before launch and after teardown. The host already used swap outside the service. The allocator counter distinguishes reserved pages from reclaimable pages in CmaFree. An initial unscored baseline (253,062 µs, p95 253,140 µs) failed the supervisor signal check due to command expansion. The corrected harness disabled expansion.

## INT4 resident draft

Build each skeleton with `npu/oxn/dsp/build-open-llvm.sh` in a separate external directory, first in both DSP search paths. The build audited 248 T0 symbols with zero HVX. Use the device-feature `vd2_probe` example, debug host and optimized DSP. Each process loads one deterministic synthetic pack, warms 16 different inputs, then repeats them four times. Timing spans submit through collect for **four** proposals including host staging, excluding KV reset and load. Each arm reports the upper median of 64 observations in µs with p95 in parentheses. Arm order runs left to right.

| Change | A1 | B1 | B2 | A2 | Decision |
|---|---:|---:|---:|---:|---|
| Original to pool row tiles and head partitions | 253081 (253139) | 85061 (85128) | 85050 (85109) | 253066 (253145) | Keep |
| Pool to HVX row reduction, scale, RMS scaling and attention values | 85068 (85138) | 18012 (18055) | 18003 (18041) | 85031 (85122) | Keep |
| Private to cooperatively packed activation groups | 18032 (18065) | 6378 (6398) | 6383 (6402) | 18012 (18069) | Keep |
| Shared to v1 nearest-even quantizer | 6379 (6402) | 4445 (4482) | 4440 (4451) | 6382 (6419) | Reject, proposals changed |
| Shared to vector peak and guarded reciprocal | 6378 (6394) | 4610 (4620) | 4604 (4610) | 6376 (6401) | Keep |
| Vector RMS sum and QK reduction | 4551 (4558) | 4015 (4033) | 4012 (4028) | 4551 (4559) | Keep |
| Parallel shortlist search | 4014 (4032) | 2787 (2828) | 2787 (2812) | 4018 (4049) | Keep |
| HVX shortlist lane winners | 2792 (2813) | 2254 (2263) | 2255 (2265) | 2788 (2833) | Keep |
| HVX activation packing with tie guard | 2253 (2265) | 1857 (1862) | 1857 (1864) | 2254 (2267) | Keep |
| Original to final, rebuilt host and explicit narrowing guard | 253078 (253134) | 1903 (1909) | 1903 (1920) | 253073 (253138) | Keep |

All retained arms reproduced the original 16 proposal arrays (SHA-256 of the printed array plus newline `6e314e601195d735f6bcdea2ba8b4b1720990cd319f19b3333d30a813198875b`). Replay and proposal agreement do not establish equal logits, target greedy parity, or accuracy on trained weights. The measured path resets KV at every anchor. No full-window result was collected. The worker count comes from successful pool acquisition. A separate diagnostic skeleton rejected any pool width other than four before submission. It completed all 80 calls (1853 µs median, 1860 µs p95) with the same proposals. The production path supports smaller pools.

The original already unpacked nibbles with HVX. The expensive scalar section reduced every eight rows and converted scales individually. The new path reduces 32 rows in registers. The existing private HOLD lease keeps weights across steps. The cited eviction sites protect a GDP kernel using the VTCM base and a command DMA that cannot fit above the resident allocation. Removing those checks could reuse overwritten data. Neither operation runs between steps of the private lease.

## Doorbell

The attended `independent_gemm_fifo` test checks the expected FP16 value of every output element, rejects overlapping writes, drains after an 80 ms gap and wraps the ring repeatedly. Each cell is wall time in µs for 512 GEMMs with T=64, K=512, O=512. Each row is a separate process. The outer ABBA compares idle policies and the inner ABBA compares queue depths.

| DSP policy | Depth 1 | Depth 8 | Depth 8 | Depth 1 |
|---|---:|---:|---:|---:|
| Original A1 | 8146 | 7392 | 7394 | 7611 |
| Immediate park B1 | 153430 | 23376 | 23714 | 141411 |
| Immediate park B2 | 155107 | 24227 | 24626 | 140474 |
| Original A2 | 8486 | 7411 | 7418 | 7652 |
| Original A1 | 7999 | 7419 | 7402 | 7637 |
| 100 µs with backoff B1 | 7943 | 7400 | 7402 | 7640 |
| 100 µs with backoff B2 | 8424 | 7393 | 7502 | 8520 |
| Original A2 | 8196 | 7415 | 7410 | 7629 |

Keep FIFO dispatch for independent plain GEMMs. Reject both parking changes. Immediate return incurs repeated RPC startup costs. The shorter window produced no consistent throughput gain. The original idle spin and cache maintenance remain. Fused and indirect commands still require exclusive ownership.

## VAE band dispatch

The attended `vae_readout` test passed all four services with the doorbell forced on. A capability bit enabled mode 6 in the stream dispatcher only for B. The call still had to drain before the output callback could use the shared buffers. Times include the full test process and host validation.

| Test | Direct A1 | Stream B1 | Stream B2 | Direct A2 |
|---|---:|---:|---:|---:|
| VAE readout µs | 321638 | 319437 | 322707 | 322206 |

Reject the mode 6 change. The overlapping times do not show a repeatable improvement.

## MiniCPM5 W8 and W4A8 scheduling

Local Q4_K_M weights, offline locked release server with `flash-npu-device`, 8192 context, 2048 microbatch, device prefill required, startup fallback disabled, no tracing, no echo or idle reprefill. The server build began before the FIFO changes. The scheduler experiment uses a fixed binary, the final DSP skeleton and unchanged scheduling code throughout. It does not measure queue gains.

Each arm launches a fresh server. The input is the first 4096 IDs returned by tokenizing the first 24,000 characters of `crates/server/src/workspace_sam.rs` at the base commit. The output is 16 greedy tokens at temperature zero, repeat penalty one and speculation explicitly disabled. W4A8 runs fast first, then turbo with the first input ID changed to 57 to force a fresh prompt. All scored requests require zero cached tokens. Compare policies within a mode. The short decode sample is not a sustained generation benchmark.

A uses mask 1021. B uses 3069, adding `PF_DYN_SPLIT`. Both worker teams use the same explicit CPU list. The L2 groups are 0–3, 4–7 and 8–11. Widths 6, 8, 10, 11 and 12 take the first 2/2/2, 3/3/2, 4/3/3, 4/4/3 and 4/4/4 cores respectively. Each cell is whole-prompt tok/s followed by decode tok/s. The last columns average only prompt rates. Width blocks ran sequentially. ABBA controls scheduling within each block, so differences between widths may include drift.

The separate eight-core static W8 plain control measured 756.01 / 34.62 tok/s. Its 16 IDs were `1729 1805 6011 483 2380 51707 7800 80 14161 390 543 1144 14712 1729 1805 1071`. All 20 strict arms matched. Each scored service required a successful SIGTERM exit, 0 B cgroup swap peak and unchanged reserved CMA availability of 506,640 pages. Final MiniCPM5 counters required nonzero dense and expert calls, no first error, all reported expert calls zero-copy and the requested MoE precision. Slab sizing can retry smaller mappings during startup. These checks do not count every CPU operator.

| Mode | Cores | A1 | B1 | B2 | A2 | Static | Dynamic |
|---|---:|---:|---:|---:|---:|---:|---:|
| strict | 8 | 736.12 / 25.12 | 641.31 / 49.41 | 760.85 / 50.71 | 783.53 / 46.71 | 759.83 | 701.08 |
| strict | 12 | 711.42 / 28.76 | 661.36 / 47.74 | 592.65 / 49.61 | 717.21 / 49.53 | 714.31 | 627.01 |
| strict | 6 | 752.86 / 45.50 | 727.05 / 45.25 | 714.45 / 32.60 | 724.79 / 44.06 | 738.83 | 720.75 |
| strict | 10 | 723.80 / 47.33 | 737.69 / 51.64 | 672.39 / 43.30 | 677.23 / 50.68 | 700.52 | 705.04 |
| strict | 11 | 687.43 / 51.68 | 712.80 / 53.20 | 694.69 / 52.25 | 704.40 / 53.24 | 695.91 | 703.75 |
| fast | 8 | 868.91 / 33.16 | 897.48 / 50.16 | 862.93 / 50.48 | 838.83 / 49.50 | 853.87 | 880.21 |
| fast | 12 | 838.75 / 53.89 | 851.69 / 35.16 | 796.19 / 35.08 | 857.50 / 51.87 | 848.12 | 823.94 |
| fast | 6 | 870.44 / 46.41 | 863.59 / 45.12 | 867.04 / 45.61 | 860.84 / 46.17 | 865.64 | 865.32 |
| fast | 10 | 851.12 / 51.85 | 826.82 / 25.07 | 906.86 / 51.58 | 893.66 / 50.44 | 872.39 | 866.84 |
| fast | 11 | 739.69 / 22.05 | 903.88 / 52.57 | 803.35 / 51.97 | 822.32 / 52.65 | 781.00 | 853.61 |
| turbo | 8 | 886.39 / 50.84 | 950.20 / 51.14 | 952.36 / 51.82 | 854.75 / 47.92 | 870.57 | 951.28 |
| turbo | 12 | 891.97 / 54.81 | 835.58 / 53.94 | 804.77 / 54.42 | 889.19 / 40.96 | 890.58 | 820.18 |
| turbo | 6 | 886.27 / 46.17 | 882.76 / 46.55 | 932.18 / 46.27 | 916.05 / 46.42 | 901.16 | 907.47 |
| turbo | 10 | 955.93 / 51.75 | 945.63 / 51.93 | 963.30 / 51.95 | 887.82 / 52.17 | 921.88 | 954.46 |
| turbo | 11 | 886.00 / 51.30 | 947.70 / 52.90 | 959.81 / 54.16 | 792.55 / 20.44 | 839.28 | 953.76 |

All 20 W4A8 processes reported 4347/4347 resident slots and 27 W4A8 MoE layers. Fast six-core A1 diverged at token two from the other 19 fast responses. All 20 turbo responses agreed within their workload. No relaxed-mode parity claim follows from this test. The highest observed two-arm prompt means were eight static cores for strict W8, eight dynamic for fast and ten dynamic for turbo. Variation, the 16-token decode window and the sequential width order make a default change premature.

## Prefill constraints

The existing `pf_route_tail` path can route a disjoint range before `pf_moe_finish_wave` drains the previous submission. It cannot overwrite that submission's descriptor or gather storage. The current MoE descriptors give offsets and tile counts but do not carry ordered per-token routing weights. The fused unpack combines CPU and accelerator outputs in route order, with separate shared-expert and residual handling. No DSP full-layer reduction was implemented. For the 2048-wide activation here, eight unpadded FP16 rows total 32,768 bytes and one FP32 row totals 8192 bytes. The 8× ratio applies to equal element widths. Neither figure measures padded traffic or accounts for the DMA needed to move intermediate results across sessions.

## Same-build VTCM handoff

MiniCPM5 W8, eight cores, static mask and the same 4096/16 workload. Native speculation was disabled at startup. B supplied the synthetic probe pack as OXVD02 and requested speculation. A used plain decoding. Both B logs showed another v73 session opening after prefill without a reported lease error. The server does not count successful draft submissions for this path. The pack has an identity shortlist of 12,800 IDs. Seeds outside it cannot draft.

| Measurement | Plain A1 | VTCM B1 | VTCM B2 | Plain A2 |
|---|---:|---:|---:|---:|
| Prompt tok/s | 862.99 | 895.19 | 904.98 | 885.01 |
| Decode tok/s | 51.17 | 19.02 | 18.92 | 51.49 |
| Equal strict IDs | 16/16 | 16/16 | 16/16 | 16/16 |

Mean accepted length was zero. This validates the observed output on the rejection path only. Reject synthetic drafting as a performance profile. A trained OXVD02 pack was unavailable. All four servers returned status zero on SIGTERM with 0 B peak swap and 506,640 reserved CMA pages available before and after. The expanded FIFO test also rejected read-after-write and write-after-read conflicts and measured 8379 / 7517 / 7433 / 7666 µs on the final skeleton.

## Qwen4 device admission

Qwen4-35B-A3B UD-Q4_K_S at 8192 context and the same 4096/16 workload enabled 336 dense W8 linears, the HC chain, fused MoE and D=256 QSA HMX. An eight-core cold control admitted 250/256 experts per layer and measured 167.52 / 19.65 tok/s. Waiting for prewarm on a second process admitted 239/256 and measured 296.34 / 26.67. Neither reached a single fully warm layer. Both reported 71,561,674,752 demand bytes, matched all 16 greedy IDs and exited cleanly on SIGTERM with 0 B peak swap and no CMA loss. Exclude both from tuning comparisons. Qwen4 has its own prefill implementation and does not read the model engine's `PF_DYN_SPLIT`.

For a controlled streamed comparison, `OXE_QWEN4_EXPERT_LIMIT_MIB=15360` admitted 212/256 experts in every layer. Each service waited for prewarm before timing. A single session held ten hot slots per layer. The table gives run order, whole-prompt and short decode rates in tok/s, demand bytes reported on exit and exact output identity. Block f compares 8/12, block g nests 6/10/11 in mirrored order so each pair forms ABBA. Block p repeats 8/12 with `OXE_NPU_MOE_PCT=86` instead of the width-dependent default. Blocks f, g and p used plain greedy decoding. Block t repeats p with built-in MTP depth five enabled. Each passed the same SIGTERM, swap and reserved CMA checks.

| Run | Cores | Prefill | Decode | Demand bytes | IDs |
|---|---:|---:|---:|---:|---|
| f8a | 8 | 280.80 | 21.80 | 80652828672 | S |
| f12b | 12 | 260.95 | 20.40 | 80660234240 | T |
| f12c | 12 | 225.52 | 11.06 | 80660234240 | T |
| f8d | 8 | 291.61 | 22.03 | 80652828672 | S |
| g6a | 6 | 261.75 | 17.83 | 80652828672 | S |
| g10b | 10 | 259.05 | 19.19 | 80660234240 | T |
| g11c | 11 | 187.35 | 14.32 | 80660234240 | T |
| g11d | 11 | 230.71 | 19.75 | 80660234240 | T |
| g10e | 10 | 239.87 | 14.17 | 80660234240 | T |
| g6f | 6 | 287.38 | 21.34 | 80652828672 | S |
| p8a | 8 | 288.90 | 20.83 | 80652828672 | S |
| p12b | 12 | 262.19 | 20.44 | 80652828672 | S |
| p12c | 12 | 247.12 | 15.74 | 80652828672 | S |
| p8d | 8 | 289.57 | 21.51 | 80652828672 | S |
| t8a | 8 | 298.23 | 23.81 | 82061918208 | S |
| t12b | 12 | 276.90 | 22.34 | 82061918208 | S |
| t12c | 12 | 249.69 | 18.35 | 82061918208 | S |
| t8d | 8 | 279.36 | 23.29 | 82061918208 | S |

- S was `1528 4021 21241 279 52304 1528 579 32480 13 198 262 5003 14289 76365 29584 2031`.
- T was `1528 4021 21241 279 14289 13 198 262 5003 14289 76365 29584 2031 6767 638 11`.

**Reject the default cross-width comparison for strict tuning.** The fifth token changed in both repetitions above eight cores with speculation disabled. The existing `resolve_moe_pct` branches on `nth <= 8`. Fixing the percentage at 86 restored S at both widths on this workload. This isolates a configuration sensitivity without establishing the more accurate numerical result. The four MTP runs each accepted 6/8 draft tokens and matched the corresponding fixed-split plain run on all 16 output IDs. This is one prompt with streamed weights. It cannot qualify a universal default.

The first W4A8 request at the experiment ceiling reported insufficient coverage and selected native MoE despite the capability banner. Reject the six-core fast 275.52 / 19.64 and turbo 317.73 / 28.52 measurements as W4A8 evidence. The server exited cleanly with zero swap and the reserved CMA allocator returned to 506,640 available pages. The supervisor was stopped before its final after-sample.

Removing the experiment ceiling under MemoryMax 26 GiB admitted 252/256 experts on eight cores. It again logged insufficient W4A8 coverage. Reject fast 337.47 / 26.14 and turbo 387.14 / 30.57 as native MoE fallback. This server exited cleanly with 0 B peak swap and unchanged CMA. No Qwen4 W4A8 ABBA qualified.

## Remaining gates

No trained OXVD02 pack or Nanbeige4.3-3B weights were available locally. No model downloads were attempted. The private INT4 lease is specific to MiniCPM5. No DSP routing or reduction, new GDN/QSA kernel, VAE stream, spin-free dispatch or model default is enabled by this change. Neither model's measured 4K prefill reached the requested throughput targets. The measurements do not qualify a release benchmark.
