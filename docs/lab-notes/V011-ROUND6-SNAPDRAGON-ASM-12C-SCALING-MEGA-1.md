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

## Round 6 review decision

Keep this change open for audit. The solve kernel improved, but the reflection and Q8 medians regressed. Streamed Qwen4, Nanbeige prefill and both image modes also need performance follow-up. Physical evidence only covers the eight-core host. The mandatory local software checks passed. The performance and exhaustive parity gates remain open.

## Round 8 requalification on Snapdragon X Plus

The Round 6 results above describe the earlier branch. For this run A is the original `5133e560` baseline. B is `93df4d66` for text and `ed10f568` for Klein and the standalone kernels, rebased onto `c7f8031e`. The image and assembly paths were unchanged between those revisions. The comparison measures the whole change since A. Both binaries were built in separate Cargo target directories with Rust 1.100.1, release mode, 16 codegen units, LTO disabled and the `flash,npu-device` features. Only the image runs use the accelerators.

### Audit changes

- Forge checks that the aligned K has a compiled leaf before accepting a projection. A negative test requests K=768 with fallback forbidden. All six fused Qwen4 projection retries check the same guard before allocating CPU scratch. The output stride and shared expert chain dimensions are checked before the corresponding writes.
- The RPC worker prefers an allowed CPU outside the compute mask. On the eight-core 6/6/7 profile Qwen4 uses six prefill workers for streamed experts and seven when fully resident. Expert I/O placement uses the admitted quota. The 10-core topology check rejects unbalanced groups.
- Packed Klein temporal reuse requires an explicit positive finite relative L2 limit. Strict binds clear it. Ideogram reference edits skip the short schedule and both endpoints retain a two-step margin. The VAE keeps the original Vulkan and HMX exclusion.
- Nano uses ordinary paired Q8 loads, removes streaming hints and restores the original reflection loop. The three-lane Q8 and solve changes remain. The assembler selects one CPU or fallback architecture flag. A zero-lane mixed dot returns before reading the pointer array.

### Measurement boundaries

The text prompt, context and seed match the 24-token series above. MiniCPM5 uses seven quiet cores. The short reduction kernels keep the earlier prefill cutovers at K ≤ 2048. All text processes use a separate temporary home, a run-local weight cache, speculation off, greedy strict decoding and a 13 GiB cgroup limit. The Qwen4 shards and derived expert cache are isolated copies on NVMe. Each image request uses a fresh server, a 19 GiB limit, the same 512×512 prompt and seed as Round 6, v73 sessions, required HMX and packed Vulkan VAE. Request times include image encoding and response retrieval. Startup and concurrent-build probes are excluded.

### Klein stage timing and parity

| Mode | A1 s | B1 s | B2 s | A2 s | A mean s | B mean s | Limit s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast, four steps | 29.434 | 24.288 | 24.442 | 24.527 | 26.981 | 24.365 | 28.29 |
| Turbo, three steps | 21.461 | 21.312 | 21.395 | 21.396 | 21.429 | 21.354 | 25.16 |

All eight outputs match the mode-specific PNG and RGB8 SHA-256 values above. Each process recorded 104 Vulkan calls. The text encoder and transformer used v73 HMX. Fast placed 72 linears on HMX and eight on CPU. Turbo placed all 80 on HMX.

The first fast arm spent 5.299 s in the encoder and 4.089 s loading and packing the transformer. These stages took 3.206 s and 1.080 s on A2. The 5.10 s difference exceeds the entire 4.91 s request gap. Processes were fresh and OS file caches were uncontrolled. The fast candidate mean is only 0.162 s faster than A2. The turbo difference is under 0.1 s. Neither comparison establishes a repeatable speedup.

The image code used all eight allowed CPUs independently of the text profile. VAE HMX was off. The single-block tiled path only handles K=32. Fast VAE times were 10.913 / 10.938 / 11.069 / 11.317 s in ABBA order. A separate probe with VAE Vulkan disabled changed the pixel hash and was rejected. Two direct shader variants failed to show consistent gains on large convolutions and were discarded. The earlier two-second slowdown did not reproduce under these conditions. The stage measurements identify a source of variation without isolating the cause of the earlier run.


### Mixed SDOT

Each cell gives median paired A/B speedup over three ABBA passes. All 90 timed comparisons beat the C implementation. The harness also checked seven formats, 128 solver and reflection widths and a zero-lane call with null pointers.

| Cores | Format | M=1 | M=4 | M=8 | M=16 | M=25 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 6 | Q2_K | 1.474× | 3.533× | 3.960× | 3.975× | 3.736× |
| 6 | IQ2_XS | 1.514× | 1.867× | 2.521× | 3.117× | 2.945× |
| 7 | Q2_K | 1.469× | 3.564× | 4.106× | 4.357× | 3.688× |
| 7 | IQ2_XS | 1.524× | 1.866× | 2.588× | 3.129× | 3.057× |
| 8 | Q2_K | 1.471× | 3.722× | 4.116× | 3.754× | 3.701× |
| 8 | IQ2_XS | 1.521× | 1.858× | 2.534× | 3.113× | 2.971× |

### Nano

Each run of `tools/bench/oryon/check.sh` includes seven ABBA passes with independently initialized inputs per worker. The table combines the initial seven passes and four repeats of the Nano section for 35 paired timings per cell. Columns show median ns per parallel iteration and median paired A/B. Each worker compared output bytes.

| Cores | Kernel | A ns | B ns | A/B |
| ---: | --- | ---: | ---: | ---: |
| 6 | solve64 | 5303.38 | 3084.92 | 1.72342× |
| 6 | reflect64 | 349.12 | 348.87 | 1.00085× |
| 6 | Q8 | 960.56 | 962.09 | 0.99936× |
| 7 | solve64 | 5313.60 | 3091.77 | 1.71759× |
| 7 | reflect64 | 349.27 | 348.99 | 0.99943× |
| 7 | Q8 | 961.49 | 961.62 | 0.99922× |
| 8 | solve64 | 5346.40 | 3104.04 | 1.72080× |
| 8 | reflect64 | 349.29 | 350.04 | 0.99991× |
| 8 | Q8 | 965.17 | 963.69 | 0.99994× |

### Strict text ABBA

Tok/s in execution order, with the arithmetic means of the two arms. Each request generated 24 tokens with zero prompt-cache hits. The three rows per model per phase are independent passes.

| Model | Phase | A1 | B1 | B2 | A2 | A mean | B mean | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 1 | Prefill | 214.815 | 223.406 | 204.350 | 206.619 | 210.717 | 213.878 | +1.50% |
| MiniCPM5 1 | Decode | 57.855 | 54.534 | 56.971 | 56.695 | 57.275 | 55.752 | -2.66% |
| MiniCPM5 2 | Prefill | 210.391 | 185.760 | 192.786 | 204.513 | 207.452 | 189.273 | -8.76% |
| MiniCPM5 2 | Decode | 56.163 | 58.139 | 56.306 | 51.392 | 53.778 | 57.222 | +6.41% |
| MiniCPM5 3 | Prefill | 219.136 | 214.324 | 199.560 | 218.424 | 218.780 | 206.942 | -5.41% |
| MiniCPM5 3 | Decode | 57.814 | 51.969 | 55.538 | 58.826 | 58.320 | 53.754 | -7.83% |
| MiniCPM5 mean | Prefill |  |  |  |  | 212.316 | 203.364 | -4.22% |
| MiniCPM5 mean | Decode |  |  |  |  | 56.457 | 55.576 | -1.56% |
| Nanbeige 1 | Prefill | 89.329 | 78.179 | 88.593 | 83.552 | 86.440 | 83.386 | -3.53% |
| Nanbeige 1 | Decode | 10.244 | 11.672 | 11.066 | 11.199 | 10.722 | 11.369 | +6.04% |
| Nanbeige 2 | Prefill | 90.745 | 93.829 | 94.802 | 74.781 | 82.763 | 94.315 | +13.96% |
| Nanbeige 2 | Decode | 9.592 | 9.146 | 11.483 | 9.666 | 9.629 | 10.315 | +7.12% |
| Nanbeige 3 | Prefill | 88.948 | 86.022 | 85.278 | 94.036 | 91.492 | 85.650 | -6.39% |
| Nanbeige 3 | Decode | 10.242 | 11.132 | 11.296 | 9.643 | 9.942 | 11.214 | +12.79% |
| Nanbeige mean | Prefill |  |  |  |  | 86.899 | 87.784 | +1.02% |
| Nanbeige mean | Decode |  |  |  |  | 10.098 | 10.966 | +8.60% |
| Qwen4 1 | Prefill | 7.986 | 8.140 | 9.224 | 9.966 | 8.976 | 8.682 | -3.27% |
| Qwen4 1 | Decode | 7.342 | 8.119 | 8.621 | 8.259 | 7.801 | 8.370 | +7.30% |
| Qwen4 2 | Prefill | 7.936 | 8.056 | 10.010 | 10.704 | 9.320 | 9.033 | -3.08% |
| Qwen4 2 | Decode | 8.332 | 9.538 | 8.149 | 4.717 | 6.524 | 8.844 | +35.55% |
| Qwen4 3 | Prefill | 7.435 | 7.894 | 10.259 | 8.503 | 7.969 | 9.076 | +13.89% |
| Qwen4 3 | Decode | 6.252 | 8.478 | 7.154 | 7.660 | 6.956 | 7.816 | +12.36% |
| Qwen4 mean | Prefill |  |  |  |  | 8.755 | 8.931 | +2.01% |
| Qwen4 mean | Decode |  |  |  |  | 7.094 | 8.343 | +17.61% |

### What changed between trials

The first six-worker streamed run reserved CPUs 0 and 7 for I/O but still averaged 6.384 tok/s decode against 8.870 for A. Replacing the timer sleep on pending expert reads with a yield and increasing the CPU barrier spin budget gave 6.915 against 7.426 over three passes at `63dc4c56`. MiniCPM5 on that build averaged 199.703 against 211.899 tok/s prefill and 54.903 against 53.414 decode.

On the partial cache, background page collapse took 298–948 ms in those six B arms. An exploratory ABBA disabling it on B gave 8.724 against 7.352 tok/s decode and 10.844 against 11.096 prefill. The final build skips this post-prewarm work in auto mode only for this streamed profile. Explicit `OXE_THP_COLLAPSE=on` still requests it. These comparisons have separate baseline runs. They cannot isolate a causal effect across passes.

### Correctness and limits

All 36 strict text responses matched their model's 24-token SHA-256 above. Each text and image scope recorded 0 B peak swap. Reserved CMA stayed at 490336 available pages before and after each request with unchanged allocation, release and failure counts. These are scope and device observations for this workload.

All requests set `OXE_FORBID_FALLBACK=1`. The baseline predates the shared guard. No candidate guard fired during the benchmarks. Explicit CPU placements in Klein were intentional. The Forge negative test exercises a forbidden miss. No physical NPU failure was injected into the six fused retry paths. These checks cannot rule out every uninstrumented fallback.

The strict image checks used synthetic reference, text-cache, packed rebind and FirstBlock tests. The full CPU-only strict image workload was excluded. The Vulkan packed convolution and transition checks passed on device.

The reflection source matches A. With ordinary loads restored, the worst Q8 and reflection medians are within 0.1% of parity, but several fall below 1.00000×. The strict per-cell performance requirement remains open.

### Round 8 decision

Qwen4 gained 2.01% in mean prefill and 17.61% in mean decode with 83 of 256 experts per layer and two I/O workers. Its first two prefill passes still trailed A. Nanbeige gained 1.02% and 8.60% respectively. MiniCPM5 lost 4.22% and 1.56%. The earlier 90% prefill gain did not reproduce against the faster baseline in this series. Both Klein modes met their time limits with exact PNG parity. Keep the PR open for further performance qualification.

Rust 1.100.1 passed workspace formatting, all-target Clippy with warnings denied, environment documentation, 25 startup checks, CLI environment scrubbing and the six-package suite (904 passed, 100 ignored). The two opt-in Forge hardware tests also passed together. The tree scan reported zero findings. Changed assembly cross-assembled for arm64 Darwin, including Wave 7 via its parent translation unit. No physical 10-core, 12-core or Darwin timing is inferred.
