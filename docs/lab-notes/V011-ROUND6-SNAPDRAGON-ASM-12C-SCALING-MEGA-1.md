# Round 6 Snapdragon assembly and scaling qualification

The baseline is `5133e560d870f703216095142dac60acf8489163`. The implementation is `65444dc4eac92b827648aca9cf401ca2863c177b`. This is local engineering evidence for Snapdragon X Plus, 8 Oryon cores, 32 GiB, Linux aarch64. Publication requires additional qualification.

## Coverage

| Item | Implementation | Qualification boundary |
| --- | --- | --- |
| P0-1 | Cached active-width barriers with L2 groups, futex waits, RPC and I/O placement, reduced wait spins | Host tests only for HMX waits |
| P0-2 | Quiet decode and wide prefill teams, stable accelerator shares, padded counters, shared Nano loader and prefill pool | 10 and 12 cores are topology cases only. Nano retains a Rayon pool alongside the spin team. |
| P0-3 | FP16-FML flags, separate score and quantization contraction policies, Clang down projection gate, assembly flags | Full server built with GCC. Standalone mixed kernels also checked with Clang. |
| P0-4 | Mixed SDOT panels, IQ2_XS single-row leaf, wider Forge and Wave dispatch | Specialized Forge leaves cover selected K values. Other aligned shapes can use VL. |
| P0-5 | FITQ crossovers and scratch, NEON KV unpack, wide Quest heads | Explicit SDOT and I8MM comparison below. No new oxq2h kernel. |
| P0-6 | Nano native tails, tiled I8MM, Q8 reciprocal and three-lane tile, cold streaming, normalization, reflection and solve | No full Nano model run |
| P0-7 | Qwen4 failed fused projections split token quads across workers | No injected physical HMX failure |
| P0-8 | Three-step temporal cache, bounded chaining, short schedules, independent VAE eligibility, tiled convolution, attention budget | Tiled production dispatch limited to aligned packed half K=32 on Snapdragon |
| P0-9 | Cached fallback guard at model, quantization, mapped expert, HMX and Vulkan retry sites | Incomplete coverage. A zero counter cannot exclude uninstrumented fallbacks. |
| P1-1 | Staggered streaming prefetch and non-temporal loads in selected leaves | No isolated timing for every modified leaf |
| P1-3 | Fewer spills in Wave 7 and LUT4 variants | Some high-pressure variants still spill |

## Protocol

Text server binaries use the flash feature with LTO disabled and 16 codegen units, the same for both revisions. Each process uses a fresh loopback port, a temporary home and a scope with swap disabled. The text server memory limit is 13 GiB. The text requests use strict greedy sampling, speculation off, 512 context, seed 7, 12 requested tokens and zero prompt-cache hits. SHA-256 covers the generated little-endian u32 token IDs. The prompt starts with “Read the following sequence carefully. ”, repeats “three five eight thirteen twenty-one. ” nine times and ends with “ Continue the sequence with numbers only.” The Qwen4 expert ceiling is 5200 MiB.

The runs set `OXE_FORBID_FALLBACK=1`. The baseline predates the shared guard. Text requests use CPU inference. An initial Qwen4 admission probe regenerated the model-adjacent derived expert cache and selected mapped experts under a 1536 MiB limit. It is excluded. Subsequent tests use an isolated copy.

## Kernel checks

Run `systemd-run --user --scope -p MemorySwapMax=0 tools/bench/oryon/check.sh` from the repository root. This compares the mixed kernel against the baseline C implementation at K=2048, N=1024. Separate lanes cover M=1 through 25, 32, 64 and 128. Interleaved panels cover multiples of four in that set. The seven formats are Q2_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. Nano reflection and triangular solve compare against scalar arithmetic for 1 through 128 rows. LUT4 was compared to baseline assembly at 1 through 16 lanes and 1 through 8 blocks. These checks do not establish scalar parity for every changed kernel.

The timed rows use 16 projections per arm in ABBA order. The table reports medians over three passes, including the median of the paired speedup ratios. Type 10 is Q2_K and type 17 is IQ2_XS. The eight-core stress run includes CPU 0.

| Cores | Type | M | A µs | B µs | A/B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 10 | 1 | 60.81 | 42.13 | 1.434× |
| 6 | 10 | 4 | 241.47 | 65.26 | 3.689× |
| 6 | 10 | 8 | 481.65 | 117.88 | 4.084× |
| 6 | 10 | 16 | 967.09 | 222.38 | 4.349× |
| 6 | 10 | 25 | 1515.81 | 411.05 | 3.677× |
| 6 | 17 | 1 | 52.70 | 34.45 | 1.531× |
| 6 | 17 | 4 | 210.58 | 112.77 | 1.864× |
| 6 | 17 | 8 | 422.56 | 165.12 | 2.547× |
| 6 | 17 | 16 | 841.48 | 267.86 | 3.141× |
| 6 | 17 | 25 | 1326.99 | 510.78 | 2.590× |
| 7 | 10 | 1 | 51.86 | 35.80 | 1.437× |
| 7 | 10 | 4 | 207.56 | 56.47 | 3.676× |
| 7 | 10 | 8 | 414.30 | 101.45 | 4.081× |
| 7 | 10 | 16 | 859.78 | 190.38 | 4.362× |
| 7 | 10 | 25 | 1401.75 | 347.74 | 3.775× |
| 7 | 17 | 1 | 45.22 | 29.63 | 1.526× |
| 7 | 17 | 4 | 181.35 | 97.00 | 1.870× |
| 7 | 17 | 8 | 361.82 | 141.80 | 2.551× |
| 7 | 17 | 16 | 730.65 | 234.89 | 3.154× |
| 7 | 17 | 25 | 1145.37 | 388.04 | 2.957× |
| 8 | 10 | 1 | 139.81 | 98.92 | 1.413× |
| 8 | 10 | 4 | 183.01 | 50.30 | 3.593× |
| 8 | 10 | 8 | 386.74 | 102.30 | 3.781× |
| 8 | 10 | 16 | 730.44 | 184.27 | 4.060× |
| 8 | 10 | 25 | 1559.24 | 393.48 | 3.997× |
| 8 | 17 | 1 | 39.41 | 25.92 | 1.520× |
| 8 | 17 | 4 | 158.56 | 87.43 | 1.807× |
| 8 | 17 | 8 | 317.87 | 124.07 | 2.540× |
| 8 | 17 | 16 | 633.70 | 201.45 | 3.143× |
| 8 | 17 | 25 | 997.46 | 331.47 | 3.079× |

All nine parity sweeps passed. Two individual M=1 comparisons lost to C, Q2_K on six cores (0.845×) and IQ2_XS on eight cores (0.612×). The scope peaked at zero bytes of swap. Global CmaFree changed from 1,438,264 to 1,476,244 KiB. The Clang 23 mixed parity run also passed on six cores.

## FITQ

The release `dispatch` example ran on CPU 6 with 11 ABBA rounds per width, repeated three times. Values are median GB/s for complete packed projections at K=2048, N=512 except Fq6 at N=4096. The two backends produced equal bits for these inputs. The table shows selected widths. Fq3p5 and Fq6 keep I8MM at width eight because both measured faster here. The Fq3p5 eight-bank SDOT path is selectable explicitly. It remains outside Auto for T≥8 on this I8MM host.

| Code | T | SDOT | I8MM |
| --- | ---: | ---: | ---: |
| Fq3p5 | 4 | 5.345 | 5.798 |
| Fq3p5 | 6 | 4.519 | 5.085 |
| Fq3p5 | 8 | 3.823 | 4.573 |
| Fq3p5 | 12 | 3.042 | 3.678 |
| Fq3p5 | 16 | 2.535 | 2.977 |
| Fq6 | 4 | 7.557 | 7.830 |
| Fq6 | 6 | 6.617 | 7.005 |
| Fq6 | 8 | 5.865 | 6.347 |
| Fq6 | 12 | 4.805 | 5.268 |
| Fq6 | 16 | 4.034 | 4.329 |
| T3p5 | 4 | 5.607 | 5.795 |
| T3p5 | 6 | 4.764 | 5.091 |
| T3p5 | 8 | 4.108 | 4.583 |
| T3p5 | 12 | 3.198 | 3.710 |
| T3p5 | 16 | 2.628 | 2.990 |
| T4 | 4 | 6.024 | 6.284 |
| T4 | 6 | 5.186 | 5.546 |
| T4 | 8 | 4.536 | 4.973 |
| T4 | 12 | 3.596 | 3.966 |
| T4 | 16 | 3.032 | 3.242 |
| T5 | 4 | 6.171 | 6.317 |
| T5 | 6 | 5.447 | 5.777 |
| T5 | 8 | 4.854 | 5.263 |
| T5 | 12 | 3.986 | 4.452 |
| T5 | 16 | 3.407 | 3.707 |

## Strict text ABBA

Each row gives tok/s in execution order and arithmetic means by arm. A is the baseline. B is the candidate. The first MiniCPM5 sequence stopped at EOS after one token, so no sustained decode is reported for that request. A second series set `ignore_eos=true` and requested 24 tokens on all models. These are short, noisy runs on a shared host. The large variation between the Nanbeige baseline arms limits interpretation of the mean.

| Model / prompt / output | Phase | A1 | B1 | B2 | A2 | A mean | B mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-15B Q4_K_M / 78 / 1 | Prefill | 208.683 | 164.687 | 207.469 | 168.883 | 188.783 | 186.078 | −1.4% |
| Nanbeige 4.3 3B Q6_K / 87 / 12 | Prefill | 65.511 | 81.545 | 72.935 | 88.312 | 76.911 | 77.240 | +0.4% |
| Nanbeige / 87 / 12 | Decode | 11.321 | 10.805 | 12.289 | 10.466 | 10.893 | 11.547 | +6.0% |
| Qwen4-35B-A3B UD-IQ2_M / 77 / 12 | Prefill | 14.757 | 16.544 | 15.282 | 18.822 | 16.790 | 15.913 | −5.2% |
| Qwen4 / 77 / 12 | Decode | 6.844 | 3.590 | 4.462 | 7.742 | 7.293 | 4.026 | −44.8% |
| MiniCPM5 / 78 / 24 | Prefill | 102.507 | 184.179 | 221.343 | 110.527 | 106.517 | 202.761 | +90.4% |
| MiniCPM5 / 78 / 24 | Decode | 47.375 | 51.351 | 48.672 | 46.119 | 46.747 | 50.011 | +7.0% |
| Nanbeige / 87 / 24 | Prefill | 86.076 | 81.770 | 87.559 | 87.426 | 86.751 | 84.665 | −2.4% |
| Nanbeige / 87 / 24 | Decode | 9.407 | 8.852 | 9.760 | 3.947 | 6.677 | 9.306 | +39.4% |
| Qwen4 / 77 / 24 | Prefill | 7.662 | 5.876 | 5.498 | 7.352 | 7.507 | 5.687 | −24.2% |
| Qwen4 / 77 / 24 | Decode | 6.609 | 5.085 | 5.612 | 6.041 | 6.325 | 5.348 | −15.4% |

Every arm in each set produced the same SHA-256 and reported zero FITQ scalar and drift fallback counts. The scopes reported zero bytes of swap. CmaFree fluctuated on the shared host, including a decrease of 22,528 KiB across the second Qwen4 sequence. Zero global CMA loss remains unverified.

| Model | Output tokens | SHA-256 |
| --- | ---: | --- |
| Nanbeige | 12 | 4f761cb467cf4e38e733d55b3ba510257e777c076277f813bf7e382034493f0e |
| MiniCPM5 | 1 | 131ae2f99ca9948629a0d0a8e69b52b975a20f9327e5d35f3daaa90963dfa1a6 |
| Qwen4 | 12 | aedf112a095a401a2965756430515f35dfea8e4ab70ee02dbe720caeb2dbe593 |
| MiniCPM5 | 24 | 67564fa0726928b5dd538abe8e247ce6c2c12688dcbbedabca53005fa4cd3b6a |
| Nanbeige | 24 | 82d051d1069f62ca7bff532c09155f3967a719d7d083512e99236e6ce94b8da2 |
| Qwen4 | 24 | cd3bdeadd221f1d14ec5206a352e6492493c0e0d0f5d5ab5489aa6d48dc18e88 |

Qwen4 used 83/256 expert slots per layer. The 6/6/7 team leaves one I/O CPU versus two at 6/6/6. A trial lending the final compute core to a second ring for narrow calls showed no reliable improvement during concurrent builds and was dropped. Streaming performance remains a merge blocker.

## Local checks

Rust 1.100.1 formatting and all-target Clippy with warnings denied passed. The locked six-package suite, two environment tests, 25 startup checks, quiet-pool and thread-tier tests, flash-npu compilation and tree scan passed. Both explicit Forge tests passed in separate processes with dispatch on and fallback forbidden. Two FirstBlock tests, the reference image test for thread and text-cache invariance, packed model rebind isolation, Adreno packed convolution bit comparison and convolution transitions passed. Synthetic parity does not establish end-to-end strict image parity.

## FLUX.2 Klein 512×512

The device builds used the npu-device feature, a separate v73 runtime, a 19 GiB limit per arm, swap disabled, HMX required, Vulkan enabled and a fresh process for every request. Each request used seed 7 and “A folded paper boat on calm water”. Times span the loopback request through response retrieval and exclude process startup. CPU work remains in the pipeline. The server reported the NPU backend for the text encoder and transformer. File descriptor sampling saw CDSP and the graphics render node. Per-kernel GPU timings were unavailable.

| Mode | Steps | A1 s | B1 s | B2 s | A2 s | A mean s | B mean s | Time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `:fast` | 4 | 28.611 | 29.947 | 30.721 | 27.969 | 28.290 | 30.334 | +7.2% |
| `:turbo` | 3 | 25.373 | 26.035 | 24.575 | 24.938 | 25.156 | 25.305 | +0.6% |

All eight responses decoded to 512×512 RGB. Each scope had zero peak swap. The reserved CMA pool had 490,336 available pages before and after every arm. Its allocation and release counters stayed at 42,322 and 8,370 pages with zero failures. This establishes zero net reserved CMA loss for these runs. Global CmaFree varies with movable file cache.

| Mode | PNG SHA-256 | RGB8 SHA-256 |
| --- | --- | --- |
| `:fast` | 6132afa751026f68f368a50ea3e023107f9bb2ad33e4f053b04df7011c5be240 | 4ca73a97a1268b651e9ecc5b601baf51f3aff9769ca6fb23df2dd7b684b59727 |
| `:turbo` | 267432a2d666c42b87a2cf7b79fb7d7d777e12db229e5557ff7fa8ada016d79a | 2ff75dee6fb9550d64913d6795815c0d4de658ccfa46d5216f3246f91cc492d5 |

Hashes are compared within each mode. A strict baseline request completed in 1,751.522 s. The next arm failed memory admission before inference. No strict CPU image ABBA result is claimed. The synthetic strict checks above cover separate invariants.

## Nano assembly ABBA

The following measurements compare baseline and candidate assembly on independent synthetic inputs per worker. Medians cover three ABBA passes. Reflection uses 63 rows and solve uses 64. Q8 uses eight lanes and 96 blocks. Each comparison checked result bytes. Times are nanoseconds per iteration of the parallel workload.

| Cores | Kernel | A ns | B ns | Median paired A/B |
| ---: | --- | ---: | ---: | ---: |
| 6 | solve64 | 5724.1 | 3657.9 | 1.579× |
| 6 | reflect64 | 840.3 | 857.5 | 0.995× |
| 6 | Q8 | 1219.2 | 1223.9 | 0.980× |
| 7 | solve64 | 7072.0 | 4452.6 | 1.588× |
| 7 | reflect64 | 848.1 | 870.9 | 0.980× |
| 7 | Q8 | 1005.9 | 1014.2 | 0.992× |
| 8 | solve64 | 11922.4 | 5911.8 | 2.017× |
| 8 | reflect64 | 802.8 | 853.2 | 0.946× |
| 8 | Q8 | 1412.1 | 1573.4 | 0.898× |

## Review decision

Keep this change open for audit. The solve kernel improved, but the reflection and Q8 medians regressed. Streamed Qwen4, Nanbeige prefill and both image modes also need performance follow-up. Physical evidence only covers the eight-core host. The mandatory local software checks passed. The performance and exhaustive parity gates remain open.
