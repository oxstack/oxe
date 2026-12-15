# Wave 18/19 on Snapdragon X Plus 8c

14 December 2026 · the X Plus mini PC · X1P42100, 32 GiB, Linux AArch64, Hexagon v73, Adreno X1-45. Base `c11cca2`, host profiling changes in `f7afc8d`. The governor was schedutil.

**No promotion.** The six strict comparisons matched token and logit hashes within each format. Nanbeige missed 375.6 tok/s and Qwen4 missed 224.1 tok/s. MiniCPM5 showed mixed gains. The in-process GPU target passed the device and end-to-end audits but added wall time.

## Whole-prompt prefill in tok/s

One Wave 15 → 18 audit pair and a separate Wave 18 → 15 timing pair per workload. Change uses the unrounded timing rates. The final column gives the first 16 hex digits of the common full-row SHA-256. The JSON contains full hashes and raw timings.

| Model and format | Input | Audit 15 → 18 | Timing 15 → 18 | Change | Logit hash |
| --- | ---: | ---: | ---: | ---: | --- |
| Nanbeige W8A8 | 2414 | 185.38 → 185.33 | 185.33 → 185.72 | +0.21% | `25beb99901224cb6` |
| MiniCPM5 W8 | 2129 | 639.05 → 623.52 | 657.68 → 619.21 | -5.85% | `228bb07462cdb19a` |
| MiniCPM5 W8 | 4064 | 505.56 → 518.08 | 506.99 → 492.85 | -2.79% | `7fa476d5b58c2278` |
| MiniCPM5 W4A8 | 2129 | 613.96 → 590.24 | 749.32 → 600.93 | -19.80% | `118565aec13f4ae1` |
| MiniCPM5 W4A8 | 4064 | 465.41 → 483.14 | 508.47 → 512.12 | +0.72% | `3f3f732e6c66a5f6` |
| Qwen4 W8 | 5548 | 202.19 → 211.14 | 212.80 → 187.11 | -12.07% | `6dfc54898533b4a3` |

**Qwen4 residency matters.** The audit pair matched at 233/256. In timing order, ready-only achieved 187.11 at 209/256, deferred pairing on the same scratch image (`q17t`, ready off) 199.55 at 228/256, and the control 212.80 at 232/256. A later ready-only repeat (`q18bt`) reached 194.28 at 231/256. No evidence of a repeatable win over Wave 15 or of removing the [earlier X Elite regression](HYPERDRIVE-BLUEPRINT.md). The timing delta mixes residency, startup state and scheduler effects.

The raw file groups requests by process under `paired` and the three in-process GPU timing arms under `triple_timing`. The b and c suffixes before t identify additional fresh processes. All model timings exclude process startup. No host builds ran during the model pairs or the triple timing processes.

## Device qualification

Built with SDK 6.7.0.0, Hexagon Clang 21.0.04 under qemu-x86_64 and the local x86_64 sysroot. The private ELF passed the v73, SONAME, export, SWIV and dependency checks. FastRPC used semicolon-separated search paths with the selected directory first and the system v73 shell directory last.

| v73 image | SHA-256 |
| --- | --- |
| Installed control | `8b7df24c80aed284657c118b172e43bce1c922420b83b533ca63075ba247d7a1` |
| Scratch | `36dc27cd5a080b80cd6d88d9e338733e102357788529065eb4547222316e7d53` |

Disassembled the linked scratch image using `hexagon-llvm-objdump -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx`. Zero vector register, predicate or vmem hits in the invoke entry, op_batch, six exec_*_locked functions, W8A8 HMX and dot drivers, MoE run and projection drivers, HC chain and attention drivers. The two undecoded words were zeros in oxn_dmatest and push. Worker HVX is intentional.

The [live differential](../../crates/oxn/src/emu/tests/wave16.rs) checked the five-command replay against separate device operations. The private pair checked all 12,288 FP16 down outputs at 0 ULP twice and preserved every mapped intermediate sentinel. T=96, K=128, F=640 exercises five down blocks and a short final strip.

Twelve more independent test processes gave these pooled medians on the scratch image. Private ran first twice per process, mapped ran after a warm-up five times. Both submitted two commands in one invoke. The medians describe the device fixture only. Host builds were active during part of this probe.

| Edge | Samples | DSP µs | RPC µs | Wait cycles | HMX cycles | Dequant cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Private | 24 | 164 | 223.18 | 2489.5 | 48987.5 | 156296 |
| Mapped | 60 | 168 | 227.60 | 4707.5 | 49006.5 | 156342 |

With full passes and the private edge enabled, `wave17_live_layers` matched 18,432 dense and 28,672 routed FP16 values with zero mismatches. The synthetic dense fixture went from 10 calls to 3 and the routed fixture from 15 to 4.

## Paired workload

Built the release server with `FASTRPC_INC=/usr/include/fastrpc` and `--features flash,flash-npu-device`. The profiling changes expose cumulative backend measurements under `OXE_TRIPLE_AUDIT=1`, the private batch counter and W4A8 layer count. Each process ran alone with the resident service stopped in a `MemorySwapMax=0` scope. An inotify open event confirmed the selected skeleton file per process. The control used the installed image and Wave 16 off. Scratch used `OXN_WAVE16_PASS=on OXN_WAVE18_READY=1 OXN_WAVE18_FFN=1`. Both used device prefill, NPU strict, triple off, prewarm off, one sequence, context 8192, no checkpoints or idle reprefill and draft depth seven.

Used the [Wave 3 HTTP](../../tools/lab/wave3_http.py) source prompt recipe at the [showcase](V0519-X-PLUS-SHOWCASE.md) lengths. Tokenize with special tokens the string `Example {n} from a Rust HTTP server. Continue the source.\n` plus 32,000 characters of `crates/server/src/service.rs` starting at offset zero (20,000 for 4064), then take the first n IDs. Request nine greedy tokens with EOS ignored and caching disabled. All rows use strict mode. Compare within each numerical format. The W8A8 and W4A8 options change arithmetic. Different inputs, residency and generation settings limit comparison with the historical chat results.

The [measurement file](X-PLUS-WAVE18-19-DSP-TRIPLE-LIVE.json) uses n for Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M (`OXN_W8A8=auto`), m/w for MiniCPM5-15B-A2.5B Q4_K_M + DSpark (W8 or `OXN_W4A8_MOE=1` on 27 layers), q for Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16. Ubatch 4096 except Qwen4 at 2048. MiniCPM5 ran short then long in each process. W8A8 was off outside Nanbeige. Each audit hash covers nine full little-endian f32 prediction rows. Token hashes cover nine little-endian u32 IDs. The t suffix marks separate audit-off timing runs in reverse order. Audit timings are diagnostic.

### Where time went

* Nanbeige used three-pass W8A8 with SwiGLU. The audit recorded 306 backend calls and 44 attention calls on each image. Of 13,025.26 ms prompt time on Wave 18, the backend accumulated 11,836.75 ms wall and 11,777.87 ms DSP. Of 16.506 billion DSP cycles, 13.512 billion were charged to prep/combine including worker waits, 2.657 billion to HMX. The private submission count was zero. The full FF width 10,752 exceeds the 8192 K bound and a split projection no longer fits the two-command contract. Even a 1024-row FP16 edge would need 21 MiB. Raising the limit would violate the scratch budget.
* MiniCPM5 W8 charged 208 → 125 and 364 → 208 MoE calls per request. W4A8 charged 259 → 156 and 468 → 260. All 10,011 W4A8 expert visits on the scratch image used the zero-copy tier. The dense path stayed W8 with zero private submissions. The recorded GEMM DSP totals were approximately 508 and 1197 ms per request for each format. These counters exclude separately managed routed work.
* Qwen4 audit had 233/256 minimum resident experts on both images, 16,810 expert visits, 7,245 zero-copy. MoE calls fell from 671 to 656. Backend calls fell from 1247 to 1187 while backend wall rose from 4963.80 to 5036.92 ms and DSP time from 4490.07 to 4491.99 ms. The audit throughput gain cannot be attributed to lower DSP time.

Backend totals span the request and may overlap host work. These counters do not partition the full critical path into CPU, I/O, attention and synchronization. HTTP residual in the file is client wall minus prompt and predicted time. VmHWM is process peak, excluding separate driver allocations.

## Wave 19 strip experiment

Recompiled only `oxn_hmx_w8a8.c` in private scratch, relinked the same objects and restamped the image. The only source change replaced the planner's `c_cands` with `{16,14,12,10,8,6,4,3,2,1}`. Intermediate widths can reduce strip launches when the next wider candidate exceeds VTCM. The existing pass ranking, bounds, K order and arithmetic remained intact. The ELF SHA-256 was `bf9da211b89cdc75aa4f7cfdf2a92f348ac12e3accfc41c8672e797adc008a6a`. The linked vector counts per function were unchanged. The device differential passed again. Nanbeige matched all nine audit rows and delivered 185.55 tok/s. There is no per-shape trace proving which additional widths were selected.

| Nanbeige timing order | Wave 18 tok/s | Wave 19 tok/s |
| --- | ---: | ---: |
| 18 → 19 | 185.72 | 186.24 |
| 19 → 18 | 186.13 | 184.84 |
| 18 → 19 | 186.10 | 186.02 |
| Median | 186.10 | 186.02 |

**Reject the candidate.** The first small gain reversed twice. The trial stayed in scratch. The host changes retain diagnostic counters only and leave scheduling, numerical formats and acceptance policy unchanged.

## In-process triple silicon

Ran [triple_prod.py](../../tools/lab/triple_prod.py) with `mini --hyperdrive mini`, an isolated release server built with `flash,flash-npu-device,hyperdrive`, scratch Wave 18, both Wave 18 switches, full passes on, Turnip, and no sibling helper. The harness assigns CPUs 0–5, sets the HMX target to 75%, disables Vulkan attention and verification and NPU verification, and runs 1734 uncached prompt tokens plus 65 greedy outputs at ubatch 2048. Separate processes for audit and timing. The Wave 19 build overlapped the initial off audit only. A separate GPU differential with shader caching disabled and `IR3_SHADER_DEBUG=cs,disasm,nocache` passed four packed Q4_K/Q6_K shapes and logged 136 occurrences of `dp4acc.mixed.low` in compute disassembly.

On verified Q6_K dense, Q4_K and Q6_K expert, and Q6_K head tiles against Oryon with activation DMA-BUF. All three modes recorded 130 HMX MoE calls per audit and 650 per timing process. All 18 outputs shared token SHA-256 `98869bbe7e13491a735d543e48d69568d47942d2931a74f0af3047aeedb3e97d`. Off, auto and on matched at 0 ULP across the audited rows (65 × 130560 f32, SHA-256 `cb7c05858fc4faae99d144eb643fbe969138cf465a5dafd1e5428adf30a6df9f`).

Each pair below shows the first request and the median of requests 2–5. Repeated identical source can benefit speculative decoding even with zero prompt cache hits. All three timing processes used zero idle ticks over five seconds.

| Mode | Prefill tok/s | Decode tok/s | HTTP wall ms | Residual ms | VmHWM KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 693.61 / 680.51 | 45.37 / 136.68 | 3933.79 / 3028.97 | 1.25 / 1.70 | 11008676 |
| Auto | 691.26 / 702.43 | 46.35 / 136.50 | 3912.49 / 2947.71 | 1.64 / 1.86 | 10981400 |
| On | 668.79 / 671.16 | 44.87 / 131.11 | 4042.67 / 3081.69 | 1.31 / 2.08 | 11024636 |

**Keep target GPU dispatch opt-in.** On added 108.88 ms first-request wall time and 52.73 ms on the repeat median relative to off. Auto dispatched no GPU target tiles.
