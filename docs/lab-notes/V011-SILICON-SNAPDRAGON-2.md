# V011-SILICON-SNAPDRAGON-2

Snapdragon X Elite, Linux AArch64, 32 GiB, 12 Oryon cores in three L2 groups of four, Hexagon v73. Base `b0ff3d54` with the changes from `42aad3f3`.

## Trained DSpark capacity gate

I read the local MiniCPM5-15B-A2.5B-DSpark GGUF v3 directory and measured consecutive tensor offsets. Architecture `dflash` has five blocks, width 2,048, FFN 8,192, 32 query and two KV heads of 128 channels, block size seven, anchor sampling, context 524,288 and target taps [2, 8, 14, 20, 26]. Shapes below follow GGUF order. Each block row applies to i = 0 through 4. Bytes are per named tensor including padding.

| Tensor | Shape | Type | Bytes |
|---|---|---|---:|
| fc.weight | 10240 × 2048 | BF16 | 41943040 |
| enc.output_norm.weight, output_norm.weight | 2048 | F32 | 8192 |
| blk.i.attn_norm.weight, blk.i.ffn_norm.weight | 2048 | F32 | 8192 |
| blk.i.attn_q_norm.weight, blk.i.attn_k_norm.weight | 128 | F32 | 512 |
| blk.i.attn_q.weight | 2048 × 4096 | BF16 | 16777216 |
| blk.i.attn_k.weight, blk.i.attn_v.weight | 2048 × 256 | BF16 | 1048576 |
| blk.i.attn_output.weight | 4096 × 2048 | BF16 | 16777216 |
| blk.i.ffn_up.weight, blk.i.ffn_gate.weight | 2048 × 8192 | BF16 | 33554432 |
| blk.i.ffn_down.weight | 8192 × 2048 | BF16 | 33554432 |
| markov_w1.weight, markov_w2.weight | 256 × 130560 | BF16 | 66846720 |
| conf_proj.weight | 2304 × 1 | BF16 | 4608 |
| conf_proj.bias | 1 | F32 | 32 (4 data) |

Total span 857,318,944 bytes. Each block has 68,157,440 matrix weights plus 17,408 bytes of norms. Five BF16 blocks occupy 681,661,440 bytes. In contrast, `oxn_vtcm_draft_v2_check.h` budgets 7,401,472 bytes including scratch and KV for two width-512 blocks, 8/2 heads of 64, two FFN matrices per block at width 1,024, a 12,800-row head and four output slots in `oxn_vtcm_draft_v2.inc`. The trained gated FFN needs three matrices.

Even discarding all scales, one block at four bits requires 34,078,720 bytes. OXVD02's W4 layout adds one byte per 16 weights, bringing this to 38,338,560 bytes per block or 191,692,800 for five. One 512-position BF16 KV window alone costs 5 × 2 × 2 × 128 × 512 × 2 = 2,621,440 bytes. Reserving that and only 524,288 scratch bytes leaves two 2,621,440-byte DMA buffers in 8 MiB, at least 15 transfers per packed layer before alignment. A smaller window does not solve weight residency.

For one sweep of the five blocks with perfect reuse across seven rows, ideal overlap still costs at least max(bytes / sustained bandwidth, MACs / sustained MAC rate). The 2 ms target requires 340.79 GB/s BF16 or 95.85 GB/s W4 with scales and 1.193 TMAC/s for 2,385,510,400 MACs. At an illustrative 40 GB/s, transfer alone takes 17.04 or 4.79 ms. These are modeled requirements, excluding projection, attention, Markov scoring, KV, synchronization and verification. They are not measured DMA limits. W4 rounding also changes the trained BF16 weights. No bitwise conversion or 2 ms trained result is established. Keep the CPU draft and omit a new DSP ABI.

## Physical protocol and decisions

Keep existing defaults. The 8/12 Qwen4 split raised mean strict 4K prefill from 293.70 to 353.87 tok/s (+20.49%). Fast improved 16.66% and turbo 44.33%. Strict decode after 4K fell 18.80% on average, driven by QB2 at 11.96 tok/s. The 8/11 alternative lost 7.83% on strict code decode. These short samples cannot separate scheduling effects from host variation. In particular, huge-page collapse varied from 1,860 to 5,650 MiB out of 12,654 MiB and the model streamed cold experts. All six plain arms executed 906 device MoE calls and 36,351 experts each, including 15,464 zero-copy. Each matched the first plain run on all five ID sequences and SHA-256 digests.

With Qwen4 MTP and eight prompt workers, 11 versus 12 decode and verify workers raised the paired strict decode means by 3.14% on prose, 62.27% on code, 12.85% on cold edit, 48.81% on warm edit and 1.90% after 4K. The corresponding speculative 4K prompt mean fell 8.17%. All 640 speculative IDs and 20 digests matched the paired plain controls with the head attached. The cold edit and 4K digests differed from the separate Q series without the head. Keep these baselines distinct.

MiniCPM5 8/11 gained 1.59% strict 4K prefill with higher strict decode means on all five workloads. Fast and turbo prose decode fell 4.29% and 4.88%. The split changed the 4K strict digest across team schedules. Each speculative run matched its own plain control for all 160 IDs and five digests. Keep separate state identities.

On MiniCPM5 12/12, HYDRA on versus cap disabled changed strict decode by +15.04%, −11.76%, −25.55%, −19.04%, +8.45% in workload order. Fast changed by +23.94%, +30.72%, −17.08%, −4.61%, −26.34%. The enabled runs include trace overhead. Turbo logged zero eligible decisions even with drafting active. The turbo control spread illustrates noise and cannot be credited to HYDRA. No blanket non-regression claim follows.

### Reproduction

Offline locked release build of `oxe-server` with `flash-npu-device`. Device prefill required, context 8192, microbatch 2048, mask 1021, native experts, echo and idle reprefill off. Both SAM switches off. Wait for Qwen4 prewarm at a 15,360 MiB expert limit (212/256 per layer). Use the first N CPUs in `4,8,1,5,9,2,6,10,3,7,11,0` with `--oxe-cpus` and matching `--threads` and `--threads-batch`. The final startup registry entries silence warnings in the timed binary. The tested scheduling code was unchanged. Startup team logs and HYDRA decisions confirmed the switches took effect.

| Arm | Prompt | Decode and verify | Configuration |
|---|---:|---:|---|
| A | 12 | 12 | Wide control |
| B | 8 | 12 | Quiet prompt |
| C | 8 | 11 | Quiet prompt and decode |
| D | 12 | 12 | MiniCPM5 control with `OXE_DSPARK_HYDRA=off` |

Each visit starts a fresh server. Select any two letters in a series to read an ABBA in service order. Q uses plain Qwen4. B and C set `OXE_QWEN4_QUIET_PREFILL=1` and `OXE_NPU_MOE_PCT=wide` to hold 80/60 overlap/serial routing at the A defaults. The earlier 37.6% result used 86/72 and a shorter output. V tests the built-in Qwen4 MTP head at depth three under strict mode with the same split switches. M uses trained MiniCPM5 DSpark depth seven, `OXE_NPU_DENSE_PCT=65`, `OXE_DSPARK_HYDRA=trace` except D, and `--oxe-prefill-cpus` with the prompt prefix. The M and V strict plain rows disable speculation in the same server before the speculative series.

Use the [prior five prompts](V011-SILICON-SNAPDRAGON-1.md#physical-sweep-protocol) from this checkout, 32 generated tokens each at temperature zero, repeat penalty one, ignore EOS. Cache only the edit pair. Reset the prompt by disabling cache on the other requests. Run strict, fast, turbo in order for M and Q. Hash strict committed logit rows via `OXE_TRIPLE_AUDIT=1`. Compare token IDs position by position. The tables show server prompt / decode tok/s including the first generated token in decode. Percentages compare arithmetic means of the two visits per letter, using unrounded values. These instrumented short generations do not establish sustained performance.

## Service telemetry

Each service checked memory.max = 27,917,287,424 bytes, memory.swap.max = 0 and OXN_ATTENDED=1 before launch. The supervisor waited for SIGTERM shutdown, read memory.peak and memory.swap.peak, then checked the reserved CMA available_pages two seconds after service exit. Automatic SIGKILL was disabled. Swap peaks are per service. The host already used swap. The device row covers queue and Y-column tests. The cache pilot is excluded from throughput comparisons.

| Arm | Exit | Peak bytes | Swap B | CMA before / after |
|---|---:|---:|---:|---:|
| device | 0 | 27721728 | 0 | 506640 / 506640 |
| MApilot | 0 | 13512445952 | 0 | 506640 / 506640 |
| MA1 | 0 | 5417410560 | 0 | 506640 / 506640 |
| MB1 | 0 | 3783561216 | 0 | 506640 / 506640 |
| MC1 | 0 | 3740405760 | 0 | 506640 / 506640 |
| MD1 | 0 | 3826421760 | 0 | 506640 / 506640 |
| MD2 | 0 | 3758616576 | 0 | 506640 / 506640 |
| MC2 | 0 | 3799736320 | 0 | 506640 / 506640 |
| MB2 | 0 | 3812999168 | 0 | 506640 / 506640 |
| MA2 | 0 | 3804495872 | 0 | 506640 / 506640 |
| QA1 | 0 | 21135847424 | 0 | 506640 / 506640 |
| QB1 | 0 | 20635701248 | 0 | 506640 / 506640 |
| QC1 | 0 | 20803719168 | 0 | 506640 / 506640 |
| QC2 | 0 | 20965306368 | 0 | 506640 / 506640 |
| QB2 | 0 | 20848926720 | 0 | 506640 / 506640 |
| QA2 | 0 | 20642242560 | 0 | 506640 / 506640 |
| VB1 | 0 | 22021132288 | 0 | 506640 / 506640 |
| VC1 | 0 | 21639663616 | 0 | 506640 / 506640 |
| VC2 | 0 | 22459506688 | 0 | 506640 / 506640 |
| VB2 | 0 | 22450855936 | 0 | 506640 / 506640 |

## MiniCPM5-15B-A2.5B Q4_K_M with DSpark

### strict

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| MA1 plain | 101.28 / 52.95 | 182.66 / 35.71 | 386.84 / 9.16 | 67.16 / 8.81 | 692.18 / 7.68 |
| MA1 | 59.29 / 56.59 | 96.41 / 88.82 | 372.85 / 64.03 | 64.22 / 64.76 | 750.65 / 59.88 |
| MB1 plain | 106.27 / 36.29 | 174.48 / 55.15 | 352.93 / 5.10 | 50.20 / 5.41 | 764.55 / 8.49 |
| MB1 | 64.63 / 56.72 | 89.70 / 43.27 | 448.61 / 58.11 | 75.59 / 73.45 | 848.51 / 59.81 |
| MC1 plain | 106.28 / 47.74 | 174.15 / 55.85 | 195.31 / 9.15 | 74.63 / 9.13 | 802.87 / 8.65 |
| MC1 | 65.29 / 61.88 | 90.43 / 86.83 | 456.51 / 67.21 | 75.17 / 66.79 | 845.88 / 63.89 |
| MD1 plain | 25.36 / 25.09 | 77.53 / 48.57 | 399.31 / 7.93 | 65.68 / 8.47 | 622.62 / 8.15 |
| MD1 | 59.96 / 58.75 | 85.39 / 76.05 | 462.42 / 61.51 | 56.84 / 81.33 | 766.71 / 40.30 |
| MD2 plain | 76.83 / 52.58 | 184.81 / 52.84 | 288.01 / 5.19 | 47.60 / 5.15 | 588.20 / 8.57 |
| MD2 | 44.49 / 39.78 | 85.91 / 75.57 | 450.04 / 63.07 | 70.83 / 79.02 | 790.10 / 68.76 |
| MC2 plain | 38.18 / 40.30 | 168.87 / 54.70 | 394.70 / 8.91 | 72.90 / 8.96 | 771.69 / 8.19 |
| MC2 | 65.55 / 61.76 | 90.23 / 93.12 | 442.18 / 67.43 | 73.74 / 78.19 | 717.07 / 63.52 |
| MB2 plain | 116.53 / 50.54 | 173.70 / 56.42 | 388.63 / 8.41 | 73.69 / 9.15 | 774.98 / 8.63 |
| MB2 | 66.65 / 61.66 | 91.04 / 47.03 | 448.39 / 63.41 | 74.07 / 37.28 | 813.88 / 39.01 |
| MA2 plain | 65.74 / 35.83 | 181.29 / 54.08 | 386.47 / 8.54 | 66.59 / 8.70 | 765.45 / 8.02 |
| MA2 | 61.65 / 56.76 | 85.00 / 44.98 | 365.35 / 28.73 | 41.17 / 65.07 | 787.80 / 58.39 |

B vs A, 4K prefill then decode in table order — +8.06%, +4.45%, -32.51%, +31.02%, -14.71%, -16.45%.

C vs A, 4K prefill then decode in table order — +1.59%, +9.08%, +34.49%, +45.16%, +11.67%, +7.72%.

D vs A, 4K prefill then decode in table order — +1.19%, -13.07%, +13.32%, +34.31%, +23.51%, -7.79%.

### fast

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| MA1 | 60.64 / 57.38 | 83.50 / 83.76 | 400.56 / 43.67 | 67.05 / 73.30 | 737.96 / 42.47 |
| MB1 | 68.41 / 59.47 | 89.20 / 38.66 | 374.68 / 52.01 | 70.23 / 73.20 | 852.70 / 62.97 |
| MC1 | 67.92 / 55.48 | 91.68 / 97.92 | 455.71 / 72.45 | 70.27 / 76.40 | 857.69 / 54.69 |
| MD1 | 20.82 / 38.37 | 81.95 / 47.29 | 301.08 / 12.04 | 21.69 / 79.71 | 790.73 / 53.48 |
| MD2 | 62.00 / 59.42 | 84.92 / 91.55 | 377.49 / 72.56 | 70.99 / 63.78 | 785.77 / 55.43 |
| MC2 | 67.39 / 60.52 | 89.32 / 97.71 | 452.32 / 65.66 | 74.41 / 88.05 | 857.93 / 52.37 |
| MB2 | 67.18 / 45.69 | 89.57 / 42.79 | 459.64 / 68.75 | 75.10 / 92.86 | 815.35 / 17.86 |
| MA2 | 42.40 / 63.82 | 31.12 / 97.72 | 398.70 / 26.49 | 31.09 / 63.58 | 720.53 / 37.76 |

B vs A, 4K prefill then decode in table order — +14.37%, -13.24%, -55.12%, +72.13%, +21.32%, +0.74%.

C vs A, 4K prefill then decode in table order — +17.63%, -4.29%, +7.79%, +96.86%, +20.14%, +33.44%.

D vs A, 4K prefill then decode in table order — +8.09%, -19.32%, -23.50%, +20.59%, +4.84%, +35.75%.

### turbo

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| MA1 | 60.91 / 74.27 | 82.23 / 97.69 | 442.67 / 23.27 | 32.66 / 78.65 | 788.84 / 58.32 |
| MB1 | 67.82 / 79.00 | 90.41 / 100.84 | 454.26 / 61.61 | 73.28 / 29.94 | 810.78 / 57.80 |
| MC1 | 66.41 / 73.01 | 89.92 / 90.42 | 448.50 / 72.36 | 74.64 / 87.87 | 824.02 / 79.86 |
| MD1 | 62.68 / 72.28 | 98.41 / 94.79 | 406.39 / 78.37 | 69.64 / 92.65 | 782.46 / 102.32 |
| MD2 | 63.75 / 76.90 | 84.52 / 100.42 | 465.44 / 80.04 | 79.56 / 57.11 | 781.38 / 102.70 |
| MC2 | 67.12 / 68.01 | 89.11 / 107.62 | 437.22 / 78.99 | 70.29 / 108.52 | 857.35 / 75.82 |
| MB2 | 52.23 / 31.82 | 89.73 / 109.48 | 451.57 / 67.28 | 74.91 / 91.32 | 853.79 / 88.97 |
| MA2 | 40.07 / 73.98 | 59.22 / 74.65 | 419.85 / 78.04 | 45.48 / 75.26 | 617.06 / 97.29 |

B vs A, 4K prefill then decode in table order — +18.40%, -25.25%, +22.04%, +27.23%, -21.21%, -5.68%.

C vs A, 4K prefill then decode in table order — +19.59%, -4.88%, +14.92%, +49.39%, +27.59%, +0.05%.

D vs A, 4K prefill then decode in table order — +11.23%, +0.63%, +13.28%, +56.37%, -2.70%, +31.75%.

### Strict checks

| Arm | ID matches vs first plain | Digest matches vs first plain | IDs vs own plain | Digests vs own plain | Warm reuse |
|---|---:|---:|---:|---:|---:|
| MA1 | 160/160 | 5/5 | 160/160 | 5/5 | 330 |
| MB1 | 160/160 | 4/5 | 160/160 | 5/5 | 330 |
| MC1 | 160/160 | 4/5 | 160/160 | 5/5 | 330 |
| MD1 | 160/160 | 5/5 | 160/160 | 5/5 | 330 |
| MD2 | 160/160 | 5/5 | 160/160 | 5/5 | 330 |
| MC2 | 160/160 | 4/5 | 160/160 | 5/5 | 330 |
| MB2 | 160/160 | 4/5 | 160/160 | 5/5 | 330 |
| MA2 | 160/160 | 5/5 | 160/160 | 5/5 | 330 |

A1 plain SHA-256 prefixes in workload order are `55550f89c102`, `d3bc6eea275f`, `d5cb45e19775`, `86863915107f`, `25cbe8a505c9`.

### HYDRA and proposal activity

Counts per mode sum all five speculative requests. Each cell gives eligible trace decisions / drafted tokens / accepted tokens. D bypasses width selection.

| Arm | Strict | Fast | Turbo | PDs | MoE calls | CPU retries |
|---|---:|---:|---:|---:|---:|---:|
| MA1 | 65 / 138 / 98 | 71 / 143 / 87 | 0 / 171 / 104 | 3 | 1976 | 0 |
| MB1 | 66 / 139 / 92 | 72 / 117 / 82 | 0 / 131 / 96 | 3 | 1973 | 0 |
| MC1 | 63 / 159 / 105 | 64 / 147 / 87 | 0 / 130 / 97 | 3 | 1971 | 0 |
| MD1 | 0 / 150 / 97 | 0 / 112 / 76 | 0 / 140 / 94 | 3 | 1976 | 0 |
| MD2 | 0 / 146 / 97 | 0 / 155 / 96 | 0 / 136 / 102 | 3 | 1976 | 0 |
| MC2 | 65 / 142 / 97 | 66 / 144 / 94 | 0 / 141 / 98 | 3 | 1968 | 0 |
| MB2 | 60 / 136 / 89 | 69 / 145 / 89 | 0 / 171 / 97 | 3 | 1971 | 0 |
| MA2 | 60 / 166 / 101 | 60 / 160 / 96 | 0 / 171 / 106 | 3 | 1976 | 0 |

## Qwen4-35B-A3B UD-Q4_K_S

### strict

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| QA1 | 10.30 / 9.17 | 21.11 / 12.30 | 59.73 / 16.04 | 44.09 / 21.55 | 309.26 / 19.78 |
| QB1 | 9.67 / 14.67 | 29.23 / 12.08 | 149.11 / 20.67 | 67.88 / 19.06 | 360.46 / 20.17 |
| QC1 | 6.98 / 10.41 | 23.74 / 8.18 | 82.74 / 22.60 | 74.46 / 23.57 | 302.83 / 21.38 |
| QC2 | 9.74 / 9.82 | 26.55 / 10.68 | 89.44 / 22.10 | 73.08 / 23.02 | 328.35 / 22.04 |
| QB2 | 10.89 / 13.66 | 28.13 / 12.53 | 133.72 / 16.54 | 25.35 / 17.39 | 347.28 / 11.96 |
| QA2 | 8.80 / 10.41 | 20.44 / 8.16 | 125.21 / 20.69 | 55.74 / 9.27 | 278.14 / 19.78 |

B vs A, 4K prefill then decode in table order — +20.49%, +44.67%, +20.29%, +1.30%, +18.25%, -18.80%.

C vs A, 4K prefill then decode in table order — +7.45%, +3.33%, -7.83%, +21.70%, +51.17%, +9.76%.

### fast

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| QA1 | 22.56 / 23.05 | 42.12 / 18.69 | 139.65 / 20.39 | 73.08 / 25.67 | 286.15 / 23.58 |
| QB1 | 31.59 / 12.97 | 77.96 / 13.77 | 172.34 / 25.57 | 70.06 / 25.67 | 329.24 / 23.38 |
| QC1 | 27.16 / 21.14 | 51.41 / 24.00 | 152.49 / 26.51 | 82.32 / 28.22 | 343.84 / 21.85 |
| QC2 | 29.57 / 25.08 | 63.63 / 20.27 | 126.85 / 23.30 | 76.71 / 24.15 | 320.88 / 20.35 |
| QB2 | 34.26 / 18.98 | 57.96 / 23.48 | 179.00 / 12.12 | 19.53 / 18.70 | 342.01 / 24.56 |
| QA2 | 19.50 / 23.72 | 47.21 / 23.20 | 124.73 / 24.62 | 53.21 / 26.43 | 289.23 / 23.35 |

B vs A, 4K prefill then decode in table order — +16.66%, -31.69%, -11.05%, -16.24%, -14.84%, +2.16%.

C vs A, 4K prefill then decode in table order — +15.53%, -1.18%, +5.69%, +10.68%, +0.52%, -10.08%.

### turbo

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| QA1 | 21.87 / 22.65 | 42.89 / 11.99 | 118.93 / 14.15 | 31.63 / 26.96 | 259.40 / 22.35 |
| QB1 | 28.72 / 20.40 | 65.48 / 24.41 | 175.34 / 23.24 | 59.54 / 27.77 | 370.91 / 26.67 |
| QC1 | 27.72 / 25.61 | 50.90 / 26.14 | 152.29 / 27.08 | 72.71 / 16.64 | 323.09 / 26.87 |
| QC2 | 28.46 / 27.24 | 45.60 / 26.90 | 143.27 / 17.49 | 73.10 / 17.34 | 310.86 / 28.57 |
| QB2 | 32.17 / 24.33 | 50.09 / 22.49 | 175.94 / 26.15 | 77.79 / 22.29 | 363.51 / 25.33 |
| QA2 | 20.19 / 17.88 | 41.95 / 23.70 | 132.47 / 13.36 | 28.21 / 21.74 | 249.44 / 16.40 |

B vs A, 4K prefill then decode in table order — +44.33%, +10.36%, +31.40%, +79.49%, +2.79%, +34.20%.

C vs A, 4K prefill then decode in table order — +24.59%, +30.40%, +48.61%, +62.01%, -30.22%, +43.06%.

### Strict checks

| Arm | ID matches vs first plain | Digest matches vs first plain | IDs vs own plain | Digests vs own plain | Warm reuse |
|---|---:|---:|---:|---:|---:|
| QA1 | 160/160 | 5/5 | — | — | 336 |
| QB1 | 160/160 | 5/5 | — | — | 336 |
| QC1 | 160/160 | 5/5 | — | — | 336 |
| QC2 | 160/160 | 5/5 | — | — | 336 |
| QB2 | 160/160 | 5/5 | — | — | 336 |
| QA2 | 160/160 | 5/5 | — | — | 336 |

A1 plain SHA-256 prefixes in workload order are `04afb964af65`, `85f55bd8f8a7`, `a6c98e32ccc5`, `0084b767eb4c`, `b42170574b67`.

## Qwen4-35B-A3B UD-Q4_K_S with speculative verification

### strict

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| VB1 plain | 11.74 / 16.36 | 24.33 / 14.83 | 97.85 / 23.28 | 74.66 / 24.54 | 334.62 / 12.14 |
| VB1 | 28.11 / 30.25 | 61.36 / 14.58 | 161.07 / 27.13 | 73.34 / 37.29 | 310.01 / 26.05 |
| VC1 plain | 9.05 / 18.84 | 22.52 / 15.24 | 57.86 / 22.74 | 67.22 / 15.34 | 300.62 / 13.90 |
| VC1 | 25.72 / 32.37 | 47.09 / 32.99 | 137.74 / 37.83 | 78.78 / 35.92 | 286.21 / 28.74 |
| VC2 plain | 6.99 / 18.50 | 22.24 / 15.73 | 53.05 / 24.02 | 69.83 / 24.61 | 293.13 / 21.57 |
| VC2 | 25.98 / 32.45 | 56.20 / 39.81 | 100.11 / 33.94 | 70.96 / 38.60 | 299.85 / 28.25 |
| VB2 plain | 12.45 / 18.46 | 28.12 / 15.09 | 81.32 / 18.63 | 76.73 / 24.83 | 328.76 / 19.37 |
| VB2 | 32.24 / 32.60 | 71.96 / 30.28 | 168.03 / 36.47 | 80.94 / 12.79 | 328.22 / 29.87 |

C vs B, 4K prefill then decode in table order — -8.17%, +3.14%, +62.27%, +12.85%, +48.81%, +1.90%.

### Strict checks

| Arm | ID matches vs first plain | Digest matches vs first plain | IDs vs own plain | Digests vs own plain | Warm reuse |
|---|---:|---:|---:|---:|---:|
| VB1 | 160/160 | 5/5 | 160/160 | 5/5 | 336 |
| VC1 | 160/160 | 5/5 | 160/160 | 5/5 | 336 |
| VC2 | 160/160 | 5/5 | 160/160 | 5/5 | 336 |
| VB2 | 160/160 | 5/5 | 160/160 | 5/5 | 336 |

B1 plain SHA-256 prefixes in workload order are `04afb964af65`, `85f55bd8f8a7`, `4ffe37d1a540`, `0084b767eb4c`, `3143079a1e90`.

| Arm | Drafted | Accepted |
|---|---:|---:|
| VB1 | 119 | 84 |
| VC1 | 106 | 80 |
| VC2 | 120 | 87 |
| VB2 | 109 | 78 |

## Checks

Offline locked device server Clippy with warnings denied, formatting, environment documentation, four HYDRA tests, 26 model MoE tests, two Qwen4 wave planner tests, quiet prompt and NPU state identity tests, and two live device tests passed. Model tests used a writable checkout-local cache after the first attempt hit a read-only cache path. The checkout supplies `python3 -I tools/ci/scan_tree.py` in place of `scripts/tree-scan.sh`.
