# Tsunami Z — v0.9.6 physical Snapdragon X Elite showdown

**Physical verification completed. Strict decode passes the full-vocabulary 0-ULP gate. Adreno FP16 fails its device correctness gate. No new opt-in deserves unconditional default promotion from these measurements.**

| Headline result | Measured |
|---|---:|
| Fastest strict 4K prefill | **854.34 tok/s** |
| Fastest W4A8 4K prefill | **986.08 tok/s** |
| Best two-run strict prefill mean | **834.02 tok/s** |
| Best two-run W4A8 prefill mean | **940.67 tok/s** |
| Fastest stacked plain decode | **58.60 tok/s** |
| Fastest stacked DSpark Rust | **88.14 tok/s** |
| Fastest stacked DSpark warm edit | **82.26 tok/s** |
| Full-vocabulary parity, T=1–16 | **PASS — 0 ULP** |
| Strict speculative ID comparisons | **164/164 passed** |
| Adreno FP16 device gate | **FAIL** |
| W4A8 measured CPU MoE tail | **0 ms** |
| Fresh prefill servers shut down cleanly | **20/20** |
| Service restored | **Active** |
| Git working tree | **Clean** |

The 1,000–1,400 strict and 1,300–2,000+ W4A8 targets were not reached.

---

## 1. Exact build identity

**Hardware:** Snapdragon X Elite, 12 Oryon cores, three four-core clusters, Hexagon v73, Adreno 1,250 MHz frequency ceiling, 30.7 GiB available physical memory capacity.

**Build:** Linux AArch64 release, Rust 1.100.1, LLVM 23.1.5, `npu-prefill,npu-device,flash`. The optional ThinLTO experiment used matching Clang, LLVM tools and LLD.

### Pinned inputs

| PR | Tsunami | Exact head SHA |
|---|---|---|
| Base | `origin/main` | `f80c18afca1624c11e08d15f81ca43993f2532bb` |
| #580 | H+I | `2f0bd16444203670e39f1bad53e0beb1d626d77c` |
| #583 | K | `4c0962784c91f3f1a8a812db527f67023f370dfd` |
| #587 | L+M | `8855599540f982538c82c01b80267f7570dab5f6` |
| #589 | N | `9de83e09fc1d25cb8822a080f057bf7a33352e06` |
| #590 | R | `47c4be63cc8ca0b929f158277222e3702ae607e3` |
| #591 | P | `8ee1c3013b20ef7295a852370644b2e83132c645` |
| #592 | U+V | `092b64041308204a6756b2d1f376cef6e6b8aa14` |
| #593 | Q | `f4f0d6d9811e06b22782879c54b162d42e09a8ef` |
| #594 | S+T | `72f72cc9aab39f8760102f8f912703f87fb10213` |

PR #589 was verified through `gh pr view`. Its actual branch is `feat/tsunami-n-dspark-t7-pure-asm-attn-neon`.

### Local stacked identity

```text
Branch  bench/v096-stacked-showdown
Commit  421fe4695df372d4349ce08592970e96c3f21d46
Tree    0c3a1720a92f4f33b6bb2ad6e8cf914ef8ed3301
```

All nine merges completed. Mechanical resolutions retained both router modules, the packed F32 router and BF16 router state, quantized panel partitioning, and the new sigmoid kernel using the fused gate input.

### Benchmark executable SHA-256

| Executable | SHA-256 |
|---|---|
| Baseline decode | `d742899f7c8ce549b62b2866c534a1cda82f156bf4cc6790ed8af165aacc3321` |
| Stacked decode | `270826ba90a7461e57d969d2f91fffe63c04a4aeed202c3a8e21d85a1569946e` |
| Stacked server with logits capture | `52dc37fa21fc6fe148ef4a06b0ca5744a6e11f9ec11465790b805427d0955fd6` |
| ThinLTO decode | `d04a92ee8a00a8676cb672aa1698285d15b6b083f135c239db74a7dfa040c580` |

The temporary benchmark harness extended the existing eight-worker limit to 12, added phase reporting and draft timing, and captured server logits after the prefill timer. Those measurement changes were excluded from the stacked Git commit and removed during cleanup.

---

# 2. Suite 1 — Cold 4,096-token prefill

MiniCPM5-15B-A2.5B Q4_K_M, F16 KV, 4,096-token input, two greedy output tokens, fresh server per measurement, disk and prompt reuse disabled, device prefill explicitly required.

The prompt used repeated indexed Python functions, tokenized and truncated to exactly 4,096 IDs. The original historical benchmark input was unavailable, so comparisons against the supplied historical figures are indicative.

Prompt token-array SHA-256:

```text
0e7e7b3396c93a921274e77c973183331cd6c53fa85054d64905f61292204465
```

All 20 runs reported `prompt_n=4096`, `cache_n=0`, and no NPU execution error. The strict configuration used native quantized MoE. W4A8 used `OXN_W4A8_MOE=on` with 27 W4A8 layers.

## 2.1 Complete prefill scoreboard

F and R denote forward and reverse order. Times are the server's measured prompt wall-clock milliseconds. Means are arithmetic means of the two throughput measurements.

| Mode | Attention | FP16 | F ms | F tok/s | R ms | R tok/s | Mean tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Strict | Auto | 0 | 5444.792 | 752.279 | 4934.435 | 830.085 | 791.182 |
| Strict | Auto | 1† | 7918.952 | 517.240 | 7845.245 | 522.100 | 519.670 |
| Strict | Hybrid | 0 | 4794.348 | 854.339 | 5033.759 | 813.706 | **834.023** |
| Strict | Hybrid | 1† | 7925.112 | 516.838 | 7912.204 | 517.681 | 517.260 |
| Strict | HMX-only | — | 5657.306 | 724.019 | 5070.639 | 807.788 | 765.904 |
| W4A8 | Auto | 0 | 4410.807 | 928.628 | 4394.554 | 932.063 | 930.345 |
| W4A8 | Auto | 1† | 7179.121 | 570.543 | 7412.412 | 552.587 | 561.565 |
| W4A8 | Hybrid | 0 | 4410.579 | 928.676 | 4501.068 | 910.006 | 919.341 |
| W4A8 | Hybrid | 1† | 7240.765 | 565.686 | 7233.131 | 566.283 | 565.985 |
| W4A8 | HMX-only | — | 4153.833 | 986.077 | 4575.175 | 895.266 | **940.672** |

† FP16 was requested, but the Adreno pipeline failed its initialization correctness check. These measurements represent fallback execution.

### Actual HTTP wall-clock including two-token generation

| Configuration | Forward ms | Reverse ms |
|---|---:|---:|
| Strict Auto FP32 | 5467.857 | 4963.149 |
| Strict Auto FP16 requested | 7942.784 | 7871.577 |
| Strict Hybrid FP32 | 4820.290 | 5077.359 |
| Strict Hybrid FP16 requested | 7948.809 | 7963.579 |
| Strict HMX-only | 5744.035 | 5095.657 |
| W4A8 Auto FP32 | 4435.882 | 4446.865 |
| W4A8 Auto FP16 requested | 7202.193 | 7494.832 |
| W4A8 Hybrid FP32 | 4434.354 | 4526.114 |
| W4A8 Hybrid FP16 requested | 7277.409 | 7257.018 |
| W4A8 HMX-only | 4178.032 | 4602.507 |

Server startup and initial weight placement are excluded from request timing.

## 2.2 Full phase breakdown

All numbers in milliseconds from `OXE_PF_TRACE`. The paired sub-batches are summed within each phase. Concurrent GPU, DSP and CPU spans overlap, so their sum can exceed wall time.

HMX includes attention and output projection spans. Glue is gather/unpack plus router plus MoE pack.

### Strict

| Run | QKV | Vulkan | HMX attn+out | MoE waves | Tail | Gather | Router | Pack | Glue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Auto 0 F | 469.98 | 3999.50 | 642.62 | 1509.97 | 650.75 | 620.27 | 269.21 | 231.07 | 1120.56 |
| Auto 0 R | 456.76 | 3573.62 | 638.50 | 1515.39 | 507.52 | 628.54 | 270.99 | 186.69 | 1086.22 |
| Auto 1 F | 465.61 | — | 659.88 | 1514.16 | 565.06 | 485.00 | 268.84 | 99.32 | 853.15 |
| Auto 1 R | 435.44 | — | 661.69 | 1508.76 | 485.37 | 492.76 | 257.48 | 92.00 | 842.24 |
| Hybrid 0 F | 456.94 | 3507.11 | 641.89 | 1507.69 | 552.46 | 537.43 | 256.94 | 108.72 | 903.09 |
| Hybrid 0 R | 468.43 | 3592.63 | 641.48 | 1508.03 | 540.63 | 517.88 | 275.25 | 123.02 | 916.14 |
| Hybrid 1 F | 421.46 | — | 657.44 | 1508.45 | 637.26 | 478.83 | 254.21 | 96.70 | 829.74 |
| Hybrid 1 R | 428.23 | — | 658.70 | 1507.45 | 546.33 | 496.22 | 251.33 | 95.05 | 842.60 |
| HMX F | 406.08 | — | 1773.38 | 1530.09 | 696.96 | 777.07 | 291.36 | 437.03 | 1505.46 |
| HMX R | 390.47 | — | 1773.99 | 1509.98 | 698.84 | 619.83 | 258.62 | 233.35 | 1111.81 |

### W4A8

| Run | QKV | Vulkan | HMX attn+out | MoE waves | Tail | Gather | Router | Pack | Glue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Auto 0 F | 456.90 | 3226.18 | 645.24 | 1276.20 | 0 | 563.44 | 262.10 | 146.78 | 972.32 |
| Auto 0 R | 451.49 | 3213.66 | 645.06 | 1277.09 | 0 | 549.61 | 258.38 | 139.80 | 947.78 |
| Auto 1 F | 414.15 | — | 657.72 | 1276.42 | 0 | 530.06 | 257.07 | 129.90 | 917.04 |
| Auto 1 R | 420.76 | — | 657.11 | 1278.08 | 0 | 563.78 | 254.31 | 146.80 | 964.88 |
| Hybrid 0 F | 450.41 | 3223.08 | 644.03 | 1274.99 | 0 | 553.37 | 274.42 | 162.83 | 990.62 |
| Hybrid 0 R | 463.51 | 3324.69 | 642.18 | 1274.80 | 0 | 602.47 | 286.01 | 205.14 | 1093.62 |
| Hybrid 1 F | 420.08 | — | 656.82 | 1274.51 | 0 | 502.53 | 255.01 | 116.21 | 873.76 |
| Hybrid 1 R | 418.70 | — | 656.12 | 1274.48 | 0 | 541.04 | 259.72 | 151.83 | 952.59 |
| HMX F | 388.44 | — | 1774.05 | 1269.23 | 0 | 568.47 | 242.49 | 179.37 | 990.32 |
| HMX R | 386.73 | — | 1775.38 | 1271.67 | 0 | 658.18 | 273.57 | 292.41 | 1224.16 |

## 2.3 Historical phase comparison

Using the supplied historical measurements and current two-run means.

| Phase | Historical ms | Stacked ms | Change |
|---|---:|---:|---:|
| Strict Auto Vulkan FP32 | 4241.0 | 3786.56 | −10.7% |
| Strict Hybrid Vulkan FP32 | 4241.0 | 3549.87 | −16.3% |
| W4A8 Auto Vulkan FP32 | 4241.0 | 3219.92 | −24.1% |
| Strict Auto MoE tail | 1734.0 | 579.13 | **−66.6%** |
| Strict Hybrid MoE tail | 1734.0 | 546.55 | **−68.5%** |
| W4A8 Auto MoE tail | 1054.8 | 0 | **−100%** |
| W4A8 Hybrid MoE tail | 1054.8 | 0 | **−100%** |
| Strict Auto glue | 1109.7 | 1103.39 | −0.6% |
| Strict Hybrid glue | 1109.7 | 909.62 | −18.0% |
| W4A8 Auto glue | 1109.7 | 960.05 | −13.5% |

**The clearest physical result is elimination of the measured W4A8 CPU MoE tail.** All ten W4A8 runs exhibited this result. The runtime reported all 4,347 W4A8 hot-tier slots resident.

Strict routing also substantially reduced the recorded tail relative to the historical reference.

These historical deltas do not isolate individual PR contributions because the earlier prompt and exact execution conditions were unavailable.

---

## 2.4 Adreno FP16 correctness investigation

**Default promotion blocked.**

The stacked server emitted an unknown-environment-variable warning for `OXE_VK_ATTN_F16`. The implementation nevertheless reads the setting. Direct testing established the actual failure.

| Device check | Result |
|---|---|
| FP32 pipeline initialization | PASS |
| Mixed FP16 pipeline initialization | **FAIL** |
| FP16-on Vulkan spans | 0 of 8 runs |
| FP32 MiniCPM5 GQA16 live parity against FP64 | PASS |
| FP32 maximum absolute error | `4.739e-6` |
| FP32 cosine | `1.00000000` |
| Storage-only GQA16 initialization | FAIL |
| Mixed shader SPIR-V validation | PASS |

The direct device probe returned:

```text
FP16=0  open ok
FP16=1  open failed vk-attn: failed one-key GQA16 device check
```

That guard verifies that one visible key returns V exactly for both KV heads and all channels. The experimental shader failed the guard on physical Adreno.

### Greedy IDs and final prompt logits

All 20 prefill requests returned the same greedy pair:

```text
[1804, 84]
```

The full 130,560-entry FP32 final prompt logits were finite.

| Comparison | Cosine | Max abs Δ | Differing entries |
|---|---:|---:|---:|
| Strict Auto 0→1, both orders | 0.9975734902 | 0.897101 | 130560 |
| Strict Hybrid 0→1, both orders | 0.9975734902 | 0.897101 | 130560 |
| W4A8 Auto 0→1, both orders | 0.9890418106 | 2.197560 | 130560 |
| W4A8 Hybrid 0→1, both orders | 0.9890418106 | 2.197560 | 130560 |

These are FP32 Vulkan versus fallback comparisons. Genuine mixed-shader logits and execution time could not be obtained because the device guard rejected the pipeline.

The observed fallback throughput penalties were substantial.

| Mode | FP32 tok/s | FP16 requested tok/s | Change |
|---|---:|---:|---:|
| Strict Auto | 791.18 | 519.67 | −34.3% |
| Strict Hybrid | 834.02 | 517.26 | −38.0% |
| W4A8 Auto | 930.35 | 561.57 | −39.6% |
| W4A8 Hybrid | 919.34 | 565.99 | −38.4% |

**Keep `OXE_VK_ATTN_F16=0`.** The device guard worked correctly and should remain intact.

---

# 3. Suite 2 — Stacked strict decode

MiniCPM5-15B-A2.5B Q4_K_M with DSpark, F16 KV, greedy strict decoding, 64 measured decode tokens per workload.

The existing benchmark's prompts were used, including the 32-token short prompt, prose, Rust Fibonacci task, and 983-token edit prefix with cold and warm speculative replay. Timing charges the complete final speculative block.

The quiet-worker placements excluded CPU 0. The 10-worker configuration also excluded CPU 4. Default steal and Split-Wave-2 policies were retained.

## 3.1 ABBA means

A is the pinned baseline, B the stacked build. Each row is a separate ABBA sequence. The baseline predates the dynamic scheduler and therefore ignores the tile setting.

All figures are tok/s.

| Workers | Tiles | Build | Plain | Prose | Rust | Cold edit | Warm edit |
|---|---|---|---:|---:|---:|---:|---:|
| 11 quiet | Off | A | 57.502 | 48.584 | 87.503 | 65.039 | 78.131 |
| 11 quiet | Off | B | **57.706** | **57.647** | 80.178 | 61.221 | 72.281 |
| 11 quiet | 64 | A | 55.738 | 60.712 | 88.433 | 61.501 | 75.194 |
| 11 quiet | 64 | B | **56.680** | 53.723 | 83.431 | 60.917 | **79.025** |
| 10 quiet | Off | A | 58.493 | 59.056 | 87.561 | 60.106 | 73.964 |
| 10 quiet | Off | B | 58.111 | 56.494 | 86.177 | **60.426** | 72.045 |
| 10 quiet | 64 | A | 57.848 | 56.303 | 88.166 | 61.059 | 72.475 |
| 10 quiet | 64 | B | 56.214 | 55.631 | 85.582 | 59.859 | **73.511** |
| 12 full | Off | A | 52.041 | 39.912 | 83.629 | 52.225 | 76.664 |
| 12 full | Off | B | 43.329 | **41.822** | 76.361 | **55.065** | 70.734 |
| 12 full | 128 | A | 51.468 | 58.563 | 75.674 | 42.477 | 75.849 |
| 12 full | 128 | B | **53.513** | 57.204 | **84.273** | **62.901** | 73.539 |

### Stacked versus paired baseline

| Workers / tiles | Plain | Prose | Rust | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| 11 / off | +0.4% | +18.7% | −8.4% | −5.9% | −7.5% |
| 11 / 64 | +1.7% | −11.5% | −5.7% | −0.9% | +5.1% |
| 10 / off | −0.7% | −4.3% | −1.6% | +0.5% | −2.6% |
| 10 / 64 | −2.8% | −1.2% | −2.9% | −2.0% | +1.4% |
| 12 / off | −16.7% | +4.8% | −8.7% | +5.4% | −7.7% |
| 12 / 128 | +4.0% | −2.3% | +11.4% | +48.1% | −3.0% |

The 12-worker samples exhibit substantial scheduling variability. In particular, the apparent 48% cold-edit improvement includes a baseline sample of only 34.947 tok/s. It is insufficient evidence for promotion.

## 3.2 Raw ABBA measurements

Within each group the execution order is A1, B1, B2, A2.

| Workers | Tiles | Run | Plain | Prose | Rust | Cold edit | Warm edit |
|---|---|---|---:|---:|---:|---:|---:|
| 11 | Off | A1 | 56.866 | 47.771 | 88.731 | 63.860 | 76.190 |
| 11 | Off | B1 | 56.981 | 57.281 | 74.492 | 58.518 | 71.009 |
| 11 | Off | B2 | 58.431 | 58.014 | 85.864 | 63.923 | 73.554 |
| 11 | Off | A2 | 58.138 | 49.397 | 86.275 | 66.218 | 80.073 |
| 11 | 64 | A1 | 54.438 | 61.100 | 86.749 | 62.061 | 71.068 |
| 11 | 64 | B1 | 57.762 | 52.285 | 78.727 | 60.873 | 75.788 |
| 11 | 64 | B2 | 55.598 | 55.160 | 88.135 | 60.961 | 82.262 |
| 11 | 64 | A2 | 57.038 | 60.324 | 90.117 | 60.942 | 79.321 |
| 10 | Off | A1 | 58.613 | 59.044 | 88.433 | 60.397 | 71.325 |
| 10 | Off | B1 | 57.619 | 57.388 | 86.206 | 60.270 | 71.062 |
| 10 | Off | B2 | 58.604 | 55.600 | 86.148 | 60.583 | 73.027 |
| 10 | Off | A2 | 58.373 | 59.069 | 86.689 | 59.816 | 76.604 |
| 10 | 64 | A1 | 59.286 | 56.785 | 87.998 | 61.465 | 72.951 |
| 10 | 64 | B1 | 56.611 | 54.794 | 85.959 | 60.476 | 71.010 |
| 10 | 64 | B2 | 55.817 | 56.467 | 85.204 | 59.242 | 76.011 |
| 10 | 64 | A2 | 56.410 | 55.820 | 88.334 | 60.653 | 72.000 |
| 12 | Off | A1 | 46.880 | 23.684 | 85.145 | 60.813 | 79.336 |
| 12 | Off | B1 | 43.479 | 25.367 | 87.880 | 61.507 | 73.651 |
| 12 | Off | B2 | 43.178 | 58.277 | 64.841 | 48.623 | 67.817 |
| 12 | Off | A2 | 57.202 | 56.141 | 82.112 | 43.636 | 73.993 |
| 12 | 128 | A1 | 58.204 | 61.162 | 91.521 | 34.947 | 76.466 |
| 12 | 128 | B1 | 53.777 | 57.305 | 85.234 | 61.958 | 74.553 |
| 12 | 128 | B2 | 53.249 | 57.103 | 83.311 | 63.845 | 72.525 |
| 12 | 128 | A2 | 44.731 | 55.964 | 59.828 | 50.006 | 75.231 |

---

## 3.3 Decode phase profiles

These are separate instrumented measurements using engine profiling and `OXE_DSPARK_PROF=1`.

All columns are milliseconds per output token except draft/step. Expert work combines routed gate/up and down. Attention combines QKV, attention core and output projection. Wait sums worker barrier time, normalized by worker and output-token counts.

The draft columns use the driver's measured cumulative draft time. Profiling overhead and scheduling stalls remain visible.

### 11 workers — quiet

| Build | Workload | Wall | Experts | Attn | Wait | Head | Router | Draft/step | Draft/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | Plain | 170.706 | 33.115 | 6.552 | 127.571 | 1.541 | 1.159 | — | — |
| Base | Prose | 20.421 | 8.297 | 3.555 | 3.783 | 1.163 | 0.611 | 8.029 | 2.634 |
| Base | Rust | 24.335 | 7.568 | 2.444 | 7.995 | 0.708 | 0.418 | 17.340 | 4.877 |
| Base | Cold | 15.517 | 7.105 | 3.072 | 0.959 | 0.829 | 0.410 | 7.176 | 2.915 |
| Base | Warm | 14.921 | 6.827 | 2.849 | 1.626 | 0.718 | 0.372 | 6.740 | 2.317 |
| Stack off | Plain | 18.267 | 8.008 | 4.553 | 3.149 | 1.382 | 0.614 | — | — |
| Stack off | Prose | 17.460 | 8.343 | 3.511 | 0.975 | 1.146 | 0.465 | 6.513 | 2.646 |
| Stack off | Rust | 11.854 | 6.472 | 2.229 | 0.659 | 0.582 | 0.305 | 5.331 | 1.416 |
| Stack off | Cold | 16.000 | 6.999 | 3.301 | 0.980 | 0.803 | 0.357 | 10.483 | 3.276 |
| Stack off | Warm | 23.389 | 7.346 | 3.105 | 6.020 | 0.667 | 0.330 | 18.984 | 5.636 |
| Stack 64 | Plain | 17.395 | 9.016 | 4.605 | 0.822 | 2.019 | 0.602 | — | — |
| Stack 64 | Prose | 16.867 | 8.040 | 3.445 | 0.921 | 1.299 | 0.449 | 6.291 | 2.457 |
| Stack 64 | Rust | 11.288 | 6.084 | 2.135 | 0.523 | 0.612 | 0.288 | 6.028 | 1.507 |
| Stack 64 | Cold | 15.823 | 7.244 | 3.438 | 0.753 | 0.956 | 0.365 | 8.738 | 2.867 |
| Stack 64 | Warm | 13.253 | 6.635 | 3.030 | 0.633 | 0.710 | 0.313 | 6.704 | 1.781 |

The repeated baseline profile encountered an extreme 127.571 ms/token barrier stall. The original baseline profile measured 17.108 ms plain and 11.509 ms Rust. I preserved the anomalous repeat because it demonstrates why the long-tail measurements cannot support a promotion.

### 10 workers — quiet

| Build | Workload | Wall | Experts | Attn | Wait | Head | Router | Draft/step | Draft/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | Plain | 17.627 | 8.006 | 4.668 | 2.234 | 1.369 | 0.795 | — | — |
| Base | Prose | 17.310 | 8.286 | 3.452 | 1.109 | 1.145 | 0.570 | 6.083 | 2.376 |
| Base | Rust | 12.016 | 6.484 | 2.183 | 0.568 | 0.610 | 0.340 | 6.156 | 1.635 |
| Base | Cold | 16.146 | 7.387 | 3.396 | 0.798 | 0.864 | 0.437 | 8.702 | 2.991 |
| Base | Warm | 13.897 | 6.844 | 3.068 | 0.661 | 0.705 | 0.375 | 7.181 | 2.020 |
| Stack off | Plain | 17.585 | 8.040 | 4.559 | 2.415 | 1.383 | 0.605 | — | — |
| Stack off | Prose | 18.026 | 8.432 | 3.590 | 1.038 | 1.143 | 0.476 | 7.216 | 2.931 |
| Stack off | Rust | 12.167 | 6.530 | 2.322 | 0.594 | 0.588 | 0.317 | 6.023 | 1.600 |
| Stack off | Cold | 16.115 | 7.173 | 3.475 | 0.826 | 0.816 | 0.368 | 9.631 | 3.160 |
| Stack off | Warm | 13.815 | 6.678 | 3.125 | 0.678 | 0.658 | 0.327 | 7.923 | 2.105 |
| Stack 64 | Plain | 17.536 | 9.181 | 4.621 | 0.743 | 2.065 | 0.599 | — | — |
| Stack 64 | Prose | 17.777 | 8.338 | 3.622 | 0.904 | 1.363 | 0.462 | 6.943 | 2.821 |
| Stack 64 | Rust | 11.665 | 6.219 | 2.247 | 0.579 | 0.637 | 0.302 | 6.143 | 1.536 |
| Stack 64 | Cold | 16.588 | 7.379 | 3.611 | 0.802 | 0.987 | 0.374 | 9.844 | 3.230 |
| Stack 64 | Warm | 13.749 | 6.714 | 3.196 | 0.646 | 0.738 | 0.321 | 7.438 | 1.976 |

### 12 workers — full

| Build | Workload | Wall | Experts | Attn | Wait | Head | Router | Draft/step | Draft/tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | Plain | 18.715 | 8.248 | 4.809 | 2.788 | 1.415 | 0.855 | — | — |
| Base | Prose | 18.560 | 8.567 | 3.729 | 1.777 | 1.237 | 0.641 | 5.817 | 2.272 |
| Base | Rust | 11.479 | 6.390 | 2.080 | 0.550 | 0.604 | 0.341 | 5.089 | 1.352 |
| Base | Cold | 21.075 | 7.671 | 3.584 | 3.584 | 0.915 | 0.473 | 12.769 | 4.589 |
| Base | Warm | 11.786 | 5.896 | 2.484 | 0.606 | 0.603 | 0.313 | 6.157 | 1.732 |
| Stack off | Plain | 18.280 | 8.208 | 4.661 | 2.871 | 1.417 | 0.614 | — | — |
| Stack off | Prose | 18.481 | 8.413 | 3.639 | 1.026 | 1.215 | 0.486 | 8.210 | 3.207 |
| Stack off | Rust | 17.441 | 6.320 | 2.152 | 4.214 | 0.575 | 0.313 | 14.239 | 3.560 |
| Stack off | Cold | 15.501 | 6.612 | 3.012 | 1.567 | 0.776 | 0.343 | 8.619 | 2.963 |
| Stack off | Warm | 12.962 | 6.308 | 2.784 | 0.801 | 0.622 | 0.294 | 7.407 | 1.968 |
| Stack 128 | Plain | 17.419 | 8.470 | 4.442 | 1.553 | 2.001 | 0.623 | — | — |
| Stack 128 | Prose | 18.106 | 8.304 | 3.335 | 1.799 | 1.313 | 0.455 | 5.858 | 2.563 |
| Stack 128 | Rust | 30.672 | 6.524 | 2.184 | 7.310 | 0.672 | 0.309 | 53.532 | 13.383 |
| Stack 128 | Cold | 17.584 | 7.669 | 3.418 | 1.088 | 0.970 | 0.383 | 11.193 | 3.847 |
| Stack 128 | Warm | 14.108 | 6.686 | 2.889 | 1.061 | 0.751 | 0.316 | 7.194 | 2.248 |

### Interpretation

The relatively stable 10-worker measurements expose the dynamic scheduling trade-off clearly.

| Plain phase | Static ms | Dynamic 64 ms | Change |
|---|---:|---:|---:|
| Barriers | 2.415 | 0.743 | **−69.2%** |
| Routed experts | 8.040 | 9.181 | +14.2% |
| Output head | 1.383 | 2.065 | +49.3% |
| Router | 0.605 | 0.599 | −1.0% |
| Overall instrumented wall | 17.585 | 17.536 | −0.3% |

Dynamic scheduling dramatically reduces barrier time, but additional expert and head work consumes most of the benefit.

The router improvement is promising. The 10-worker static plain router fell from 0.795 to 0.605 ms/token, a **23.9% reduction**.

Compared with the supplied historical references:

| Metric | Historical | Stacked 11c / 64 |
|---|---:|---:|
| Plain ms/token | 17.884 | **17.395** |
| Rust ms/token | 10.775 | 11.288 |
| DSpark prose draft ms/token | 2.325–2.795 | 2.457 |
| DSpark Rust draft ms/token | 2.325–2.795 | **1.507** |
| DSpark cold-edit draft ms/token | 2.325–2.795 | 2.867 |
| DSpark warm-edit draft ms/token | 2.325–2.795 | **1.781** |

---

# 4. Strict exactness — full-vocabulary proof

## PASS — 0 ULP

The parity harness replayed each verify width from T=1 through T=16, restoring the same prefix before each width and writing every lane's finite FP32 logits in little-endian order.

| Property | Verified value |
|---|---:|
| Vocabulary size | 130,560 |
| Verify widths | 16 |
| Total vocabulary rows per file | 136 |
| FP32 values per file | 17,756,160 |
| Bytes per file | 71,024,640 |
| Files compared | 10 |
| Differing bytes | **0** |
| Maximum ULP difference | **0** |

### Common SHA-256

```text
15ab929c7a42190dfe4699663ba78bbf0d3b5d5bf1c00e1feb4ed02e3062c307
```

| Workers | Configuration | Result |
|---|---|---|
| 11 | Baseline static | Identical |
| 11 | Stacked static | Identical |
| 11 | Stacked dynamic 64 | Identical |
| 10 | Baseline static | Identical |
| 10 | Stacked static | Identical |
| 10 | Stacked dynamic 64 | Identical |
| 12 | Baseline static | Identical |
| 12 | Stacked static | Identical |
| 12 | Stacked dynamic 128 | Identical |
| 11 | Stacked packed F32 router | Identical |

All ten artifacts also passed direct byte-for-byte comparison before deletion.

### Strict greedy speculative acceptance

| Test group | Passed |
|---|---:|
| Main ABBA matrix | 96/96 |
| Initial instrumented profiles | 36/36 |
| Additional baseline profiles | 12/12 |
| Packed router ABBA | 16/16 |
| ThinLTO Rust ABBA | 4/4 |
| **Total** | **164/164** |

Each comparison checked the seed and all 64 generated tokens against the corresponding plain sequence.

The full-workload plain token-array transcript also produced the same SHA-256 across all main baseline and stacked runs:

```text
c94f793455832a5806237e29f6891d45ec1a83abc2bc2559c9294ce0e34a3869
```

This establishes strict greedy CPU decode and verify parity for the measured workloads and configurations. Sampled decoding, cross-mode KV isolation and persistent-state replay were outside this measurement suite.

---

# 5. Optional optimization checks

## 5.1 ThinLTO and Oryon-targeted compilation

Matching LLVM 23 tools were installed. The ThinLTO build succeeded with Clang, `llvm-ar`, LLD, Oryon targeting and linker-plugin LTO enabled.

11 quiet workers, static tiles, standard release A versus ThinLTO B.

| Run | Plain tok/s | Rust tok/s |
|---|---:|---:|
| A1 | 58.411 | 85.304 |
| B1 | 54.787 | 83.184 |
| B2 | 54.692 | 84.088 |
| A2 | 54.879 | 83.349 |
| Standard mean | **56.645** | **84.326** |
| ThinLTO mean | 54.740 | 83.636 |
| Delta | **−3.36%** | **−0.82%** |

All Rust speculative comparisons passed.

**Recommendation:** retain the standard release configuration. ThinLTO earned no speed promotion.

## 5.2 Lossless packed F32 router

Supplemental 11-worker static ABBA with `OXE_ROUTER_PACKED_F32=0/1`.

| Run | Plain | Prose | Rust | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| Off A1 | 6.233 | 52.398 | 62.045 | 57.239 | 72.847 |
| On B1 | 55.925 | 56.984 | 86.043 | 64.351 | 74.253 |
| On B2 | 55.930 | 56.761 | 86.136 | 60.135 | 69.577 |
| Off A2 | 54.776 | 56.557 | 85.975 | 58.935 | 72.491 |

The first control sample suffered an extreme stall. The packed configuration passed the full-vocabulary 0-ULP gate and all speculative comparisons, but this timing series cannot establish a reliable speed gain.

**Recommendation:** retain opt-in status.

---

# 6. Suite 3 — Qwen4

Qwen4-35B-A3B UD-Q4_K_S was present locally. Mistral 5 Nano was absent.

The Qwen4 runtime reported 100% resident experts and an 18.06 GiB CPU arena. Both fresh servers received the same 11-token prompt and generated 32 greedy tokens.

| Measurement | IRQ avoidance off | IRQ avoidance on |
|---|---:|---:|
| Decode workers | 8 | 9 |
| Prefill workers | 8 | 9 |
| Cached tokens | 0 | 0 |
| Prompt ms | 3114.008 | 1624.946 |
| Prompt tok/s | 3.532 | 6.769 |
| Decode ms | 5050.813 | 6035.950 |
| Decode tok/s | **6.336** | 5.302 |
| Generated IDs | 32 | 32 |
| Token parity | PASS | PASS |

IRQ avoidance improved measured prompt time but reduced decode throughput by **16.3%** in this single-prompt check.

The automatic worker count changed alongside placement, and the observed speeds were unusually low. This is useful as a functional sanity check, with insufficient evidence to qualify a release performance claim.

---

# 7. Promotion recommendations for v0.9.6

| Candidate | Decision | Physical evidence |
|---|---|---|
| `OXE_VK_ATTN_F16=1` | 🔴 **Block** | Failed one-key device correctness gate. All eight requested mixed runs fell back. |
| W4A8 100% HMX routing | 🟢 **Retain for W4A8** | Zero measured MoE tail in 10/10 runs, full hot-tier residency. |
| Strict native 92% routing | 🟢 **Retain** | Strict Hybrid tail averaged 546.55 ms against the historical 1734 ms. |
| `OXE_DYNAMIC_TILES=64` | 🟡 Keep opt-in | Barrier savings offset by expert and output-head overhead. |
| `OXE_DYNAMIC_TILES=128` | 🟡 Keep opt-in | Interesting 12-worker results, excessive variance. |
| `OXE_ROUTER_PACKED_F32=1` | 🟡 Keep opt-in | Exact logits, inconclusive timing. |
| `OXE_CLANG_THINLTO=1` | 🔴 Keep disabled | −3.36% plain and −0.82% Rust. |
| Strict Hybrid attention | 🟡 Strong candidate | Highest strict prefill mean, 834.02 tok/s. |
| W4A8 HMX-only | 🟡 Strong candidate | Highest W4A8 mean, 940.67 tok/s, but appreciable run variance. |
| Qwen4 IRQ avoidance | 🟡 Investigate | Identical IDs, lower single-prompt decode speed. |
| Standard stacked CPU kernels | 🟢 Exactness gate passed | Identical full-vocabulary logits across tested widths, pools and schedules. |

### Highest-priority follow-up

1. Fix the Adreno GQA16 mixed and storage-only one-key device checks before reconsidering FP16. Preserve the runtime rejection guard.
2. Reduce dynamic scheduling overhead in the output head and routed experts. The measured barrier reduction is real, but overall throughput remains inconsistent.
3. Investigate the occasional long worker waits, particularly with all 12 cores participating. Repeat the release measurements with tighter idle and scheduling controls.
4. Recheck Qwen4 with matched worker counts to separate IRQ placement from pool-size effects.

**No promotion PR was opened.** The results do not justify a new unconditional default.

---

# 8. Final host hygiene

| Check | Final state |
|---|---|
| `systemctl --user start oxe.service` | Completed |
| Service state | `active` |
| `oxe status` | Clean, idle, no loaded model |
| Benchmark server processes remaining | **0** |
| Installed server processes remaining | **0** |
| Forced kills | **0** |
| Strict DMA reservation released per run | 9,546,285,056 bytes |
| W4A8 DMA reservation released per run | 8,388,657,152 bytes |
| NPU execution errors | **0/20** |
| GGUF modifications | None |
| Installed executable or DSP modifications | None |
| Temporary builds, caches, harnesses and raw scratch artifacts | Removed |
| Original checkout restored | Yes |
| Git working tree | Clean |
| Local stacked branch | Retained for reproducibility |
| Remote pushes / PRs | None |

The runtime confirmed reservation release on all 20 measured NPU servers. Shutdown used graceful termination, and no benchmark processes remained.

**Final verdict:** Tsunami Z establishes a strong strict CPU exactness result and a genuine W4A8 MoE-tail elimination. The physical evidence does not establish the hoped-for end-to-end throughput breakthrough. The most consequential finding for v0.9.6 is the Adreno FP16 device rejection, which should remain a release promotion blocker.