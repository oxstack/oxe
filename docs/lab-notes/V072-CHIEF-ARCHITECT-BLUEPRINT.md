# v0.7.2 / v0.8.0 chief architect blueprint

**Decision for v0.7.2 — protect edit history first, then reduce the cost of each exact target pass.** On a replay accepting 204/204 proposals, a larger acceptance margin has zero upside for that trace. On a summary accepting none, the fastest draft may be no draft. Measure milliseconds per committed token, including rejected rows, rollback and synchronization. For images, fund attention and projection work together. Either alone misses 25 seconds even at infinite speed.

**Decision for v0.8.0 — schedule independent work by shape and measured completion time.** Try dense image and speech blocks before replacing a good CPU draft. Require each offload to beat the fastest eligible local implementation after conversion, contention and startup. A 2–10× opportunity below refers to the named stage or comparison. Only a timed complete request can earn a product claim.

| Rank | First comparison | Proposed pass condition |
|---:|---|---|
| 1 | Opening-copy protection and Qwen4 tier calibration | ≥10% less paired edit time, then all 16 rows ordered |
| 2 | Shared-query attention vs current 13.92 s | ≤4.64 s with GPU handoff |
| 3 | Fused v73 epilogues vs staged projections | ≥1.2× stage and ≥10% live gain |
| 4 | Oryon paired panels vs current wide verify | ≥1.5× at M16 |
| 5 | Metal verify and SME2 vs current dispatch | ≥10% live decode gain before the 2× external sweep |
| 6 | Resident GDN and shared QSA gathers | ≥8% wall gain |
| 7 | Core ML plus Metal vs fastest solo | ≥1.25× complete dense block |
| 8 | H14 HWX chain vs separate resident calls | ≥2× inclusive chain speed |
| 9 | Independent draft and verify queues vs serialized | ≥1.3× mixed throughput |
| 10 | M1 paired SDOT vs current DotProd | ≥1.2× paired throughput |

## Evidence boundary

Source audit of [main at 0027cf0](https://github.com/oxstack/oxe/tree/0027cf0ee6ce1fc57d9ff3f70ed4f040eed8492d), 15 December 2026. No new hardware measurements. Paths below are repository-relative. The following note snapshots also pin the neighboring JSON where present. The two ANE implementations are branch work. Reconcile their shared crate before integrating either.

| Receipt | What to carry forward |
|---|---|
| [Dense W4A8](V071-DENSE-W4A8.md) | Synthetic GEMMs exclude staging. The image trace includes it. |
| [M4 Pro tiers](V071-MONOTONIC-FAST-TURBO.md) | 144 timed observations, 48 strict HTTP comparisons, three rotations |
| [Elite tiers at c3a32ec](https://github.com/oxstack/oxe/blob/c3a32eca6b6413884b723d0685d19937ea4af94f/docs/lab-notes/V071-SNAPDRAGON-TIERS.md) | 30 strict matches, ten decode workloads, three missed Qwen4 floors |
| [Opening probe and ASM at 715c779](https://github.com/oxstack/oxe/blob/715c77909135a5e7ebf94c560b290c29a58f0bb0/docs/lab-notes/V072-CROSS-SILICON-ASM.md) | Paired edit replay, isolated image repeat, single-core packed scans |
| [Linux H14 at 1e38a9f](https://github.com/oxstack/oxe/blob/1e38a9f4843f237811b74ed462dfe5308b468f90/docs/lab-notes/V072-M2-LINUX-ANE.md) | Synthetic spatial GEMM, synchronous DRM, no live model routing |
| [macOS scout at 1913bb5](https://github.com/oxstack/oxe/blob/1913bb5e1277fb2af7ab1b8105a351b90ab57464/docs/lab-notes/V072-APPLE-ANE-SCOUT.md) | Synthetic paired projections plus a separate live CPU-target run at 44bb78f |

## Rooflines and dispatch costs

For M rows, K inputs and N outputs count two operations per MAC. For a cold dense pass with weight bytes per element w and activation/output bytes a/b, minimum traffic is `wKN + aMK + bMN` plus scales, biases and any intermediate spills. Bound device time below by `max(bytes/BW, 2MKN/P)`. Add non-overlapped submission, conversion and drain. For resident reuse count only actual transfers across the boundary being modeled. For concurrent engines apply **one** shared DRAM bound to combined traffic. A 1 GB compulsory read alone costs 1000/BW ms. Decimal GB/s throughout.

| Silicon and backend | Peak GB/s · ms per GB | Advertised compute and nominal NPU ridge (ops/byte) | Observed useful work and smallest relevant controls |
|---|---|---|---|
| [X Elite X1E-80-100](https://docs.qualcomm.com/doc/87-71417-1/87-71417-1_REV_F_Snapdragon_X_Elite_Product_Brief.pdf) / [X Plus X1P-42-100](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-X-Plus-8-Core-Product-Brief.pdf), Linux, 12/8 Oryon cores, LPDDR5x | 135 · 7.41 each | Hexagon v73 45 TOPS · 333.3, Adreno 3.8/1.7 TFLOP/s | Elite W4 1024×4608×13824 in 31.95 ms ≈4.08 effective TOPS. [Elite ring](WAVE-HMX-WIDE-VERIFY-BATCH.md) 0.625 µs median. [Plus](WAVE21-EXACT-Q4K-HMX-AND-DOORBELL.md) empty FastRPC 47.762 µs, one batch echo 64.792 µs, 64 amortized 1.3534 µs each, ring 0.573 µs. |
| [M4 Pro](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/), macOS, 8P+4E, Metal V3 and SME2 | 273 · 3.66 | [M4 family](https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/) ANE 38 TOPS · 139.2 | Ideogram W8 M128 ANE-preferred 12.23 vs Metal 5.19 effective TOPS. M8 K=N=64 FP16/W8 median Core ML 89.2/108.2 µs, Metal 131.2/104.3 µs. |
| [M2](https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/), Linux, 4P+4E, H14 DRM and Vulkan | 100 · 10.00 | 15.8 TOPS · 158 | M256 D2048 FP16 2.235 TFLOP/s inclusive, 2.944 packed. Small spatial M8 D512 mean 140.5 µs. Historical one-row median 118.48 µs including clear and work. [Vulkan Q8_0](APPLE-SILICON-MLX-ASM-VULKAN-BLUEPRINT.md) M4096 reached 1.5081 effective TFLOP/s in one pass. |
| [M1](https://www.apple.com/euro/business/mac/pdf/Apple-at-Work-M1-Overview.pdf), [Pro / Max](https://www.apple.com/newsroom/2021/10/introducing-m1-pro-and-m1-max-the-most-powerful-chips-apple-has-ever-built/), [Ultra](https://www.apple.com/newsroom/2022/03/apple-unveils-m1-ultra-the-worlds-most-powerful-chip-for-a-personal-computer/), macOS DotProd and Metal | [≈68.25](https://www.high-yield.net/compare) / 200 / 400 / 800 · 14.65 / 5 / 2.5 / 1.25 | Base GPU up to 2.6 TFLOP/s. Model 11 TOPS per 16-core ANE, Ultra 22 · ≈161 / 55 / 27.5 / 27.5 | No matching M1 trace or dispatch floor in this set. Qualify each SKU separately. |

Peak-equivalent ratios are 9.1% for Elite W4, 32.2% for M4 W8 and 14.1%/18.6% for M2 inclusive/packed. These compare operation counts across precision conventions. They cannot measure utilization. W8 Core ML stores compressed weights with floating inputs. Apple GPU and SME2 sustained peaks, bare GPU launch costs and ANE-only dispatch latency are unresolved. A ring echo omits kernel work. The M2 Vulkan helper includes setup and pads to 256 rows. Never subtract these controls blindly.

**Calibration before routing.** Per SKU measure cold load, first use, 1,000 warm empty submissions where supported, tiny dependent kernels and 1/8/64 chained operations. Fit intercept and slope, record p50/p95 host submit-to-readable and device timestamps separately. Sweep aligned streams beyond LLC and cache-resident compute with fixed precision, core count and thermal state. Replace advertised bounds with sustained per-path curves. Repeat under paired load. M2/M3 macOS use feature-probed Metal and DotProd/I8MM controls with their own calibration. No interpolation from M4.

## Admission contract for all ten experiments

* **Exact replacement** means zero differing output bits against the unchanged path on the same backend, including signed zero, intermediate rounding boundaries, committed KV, recurrent state and full logits. Reject nonfinite results. Test cancellation, tails, extreme scales, ties and rollback at every proposal depth. A single mismatch removes the replacement from strict. Matching strings or repeated device bits alone cannot certify this.
* **Strict speculative decoding** keeps the plain target winner at every greedy position. Draft precision may change only in private scratch. For sampling retain the actual normalized proposal q after filters, accept with min(1,p/q) on its support, then draw from normalized max(p−q,0) on rejection. Test disjoint, equal, zero-mass and tiny-tail cases against an enumerated oracle. Fall back to plain sampling when q is unavailable. Log RNG consumption and test distributions separately from greedy replay.
* **Backend qualification** compares speculative to plain with identical prompt chunks, backend, KV layout and CPU tail after a reusable system anchor. Independently check finite full-vocabulary logits, error distributions and KL to FP32 and llama.cpp Metal on macOS using the [Wave 5 protocol](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md). Reject regressions against the frozen qualified baseline. Cross-backend top-1 alone settles neither accuracy nor identity.
* Always prefill under `FastMode::Strict`, including relaxed requests. Key prefix and disk state by model, backend, layout and prompt schedule. Clamp strict reuse and both `StateStore` and `PrefixStore` writes to at most `fast_taint_pos`. Test fast→strict, turbo→strict, backend switches, session eviction, restart, partial hits and cancelled branches. A temporary full verifier cannot repair tainted history.

## Ranked experiments

Order reflects measured user impact, confidence and dependency cost. All gates and speed ranges below are proposals unless explicitly described as observations. Paths within a named source directory are relative to it.

### 1. Protect copies and calibrate Qwen4 by future cost

**Evidence.** M4 Pro Qwen4 strict/fast/turbo prose ran 58.1/101.9/82.6 tok/s and code 69.1/105.3/76.6. Fast gained 75.4% and 52.4% over strict. Turbo raises the margin from 0.80 to 1.90 and lowers the expert floor from six to four of eight. A substitution can change the suffix, routing, future proposal hit rate and KV. Fast prose alone varied from 61.0 to 117.3 with order. Attribution to margin alone remains unproven. Elite prose ran 82.1/79.7/78.2 while code ran 56.0/79.0/155.6. A global clamp risks deleting a real win.

**Design.** Port `copy_deadline` from 715c779 in `crates/server/src/generate.rs`. For eligible greedy wide DSpark keep the initial block covering 16 outputs exact. A six-token opening echo within the first 256 prompt tokens or verified copy of at least four during the probe sets a floor of 256 generated tokens. Extend by max(previous, decoded + 64) with saturation. Expire unconfirmed probes. Keep Qwen4 DFlash2 as a separate experiment with its own evidence trigger. Never charge this change to strict.

In `crates/server/src/engine.rs`, `qwen4_engine.rs::effective_relax_delta`, `crates/qwen4exp/csrc/flash_graph.cpp` (Two-Wave Head) and `crates/model/src/dflash.rs` linear/tree walks, test a shared decision table. First replay frozen prefixes with full routing, sweeping δ = 0/0.5/0.8/1.1/1.4/1.9. Then cross with floors 8/6/4, fixed draft rows and depth. Hold gap_lock, QSA budget, attention chunking and edge layers fixed during the margin sweep. Then vary each independently. Keep Qwen4’s 32,768-row hot prefix and the full target vocabulary available. Record first changed winner, top-two gap, expert mass removed, rejected suffix and next 32 committed tokens' cost. Run free generation separately to capture feedback.

Compute normalized top-8 entropy H = −Σ pᵢ ln(pᵢ)/ln(8) over renormalized target top eight. Start with δ=0 outside [0.25,0.75], cap inside at 0.8 fast and 1.1 turbo, retain gap taper. Fit cutoffs on held-out prompts per model and backend, freeze before the benchmark. If the head lacks top eight, test a fused local top-eight merge against its cost, otherwise disable the new relaxation. No second vocabulary pass. Keep exact copies, sampled paths and Nanbeige's exact target. For saturated replays optimize row count and dispatch. For low yield shorten depth 7→4→2→0 using prior elapsed time per committed token, isolated by session, backend and tier.

Both pred and cand must pass hard locks for EOS/EOG, end, think and tool markers, digits, logic/comparison operators, negation, booleans, nulls, control and import keywords and `::`. Apply 0.35× once if either side is tight (identifiers and delimiters). Differential-test Rust and C++ in both directions. Preserve edge layers, bypass pruning in prefill and for nt>16, skip zero terms before multiplication, renormalize survivors and restore full routing on invalid mass.

**Gate.** Elite MiniCPM5 warm turbo 88.35→210.00 tok/s (+137.7%), relaxed acceptance 1,013/1,478→1,111/1,111. Turbo pair wall improved 17.6%, fast pair worsened 1.1%, unchanged strict warm moved +24.2%. Target ≥10% lower paired wall on affected replays and ≥1.25× prior turbo on M4 prose/code. Kill the rule on false-echo regressions over 3% or failed final matrix. Transfer the evidence trigger to Metal and Vulkan only with backend-local histories.

### 2. Share K/V across queries before changing precision

**Physics.** In `crates/image-dit/src/ideogram46.rs::online_rows`, a 4608-wide QKV row strides 54 KiB. One relaxed 64×256 FP32 K+V gather already takes 128 KiB per worker. Two queries can halve inner K/V loads. A 3–5× stage win requires additional gains from vectorization, layout or the GPU.

**Design.** Within one head pair adjacent queries. Interleave NEON FMLA for both scores against one K vector, then apply each online maximum and scale independently to a shared V stream. Keep the existing 16-way reduction topology by splitting register work into bounded subpanels, spilling partial vectors to aligned scratch if needed. Compare 1/2/4 queries, scalar odd tail, asymmetric skip masks and cancellation. Preserve key order, f64 fold above 8192 and exact FP32 results. Test FP16 storage with widening separately in relaxed mode only.

On Adreno add a noncausal `Op` in `crates/gpu/src/spirv_jit.rs` and a resident pass in `crates/gpu/src/resident.rs`. Stage 8 or 16 keys at a time (16 or 32 KiB FP32 K+V), 64/128 threads, 2/4/8 queries, check device limits. Preserve the logical 64-key boundary and one writer per output. Include QKV transfer and return to HMX. [Adreno integer tiles](X-ELITE-ADRENO-X185-HYPERDRIVE.md) already lost to 12 cores. This test needs actual cross-query reuse. Transfer to Metal threadgroups and Asahi, then GQA heads sharing KV or QSA branches sharing selected pages with distinct causal masks.

**Gate.** Replay 1024 and 1044 rows plus 8191/8192/8193 and long causal contexts. Require ≥1.5× CPU stage or ≥3× resident GPU including handoff, stretch 5×. At 13.92 s that means 4.64–2.784 s and only 44.69–42.834 s total with other stages fixed. Reject any exact mismatch or slower complete step.

### 3. Keep dense v73 projections and epilogues together

**Evidence.** `crates/oxn/src/lib.rs` defines `CAP_GEMM_W4A8` bit 19, `GemmW8a8Args` and `BatchCmd`. Check `device.rs::supports_gemm_w4a8` before command 18 flag 0x20. Group 128 moves 2,304 vs 4,352 bytes per 32 columns, including scales and bias. Packed transfer and two readouts together yielded 45.96→28.39 ms (1.62×) at 1024×4608×12288. M=1 regressed 7.89→8.49 ms. At B=8/16 only 25/50% of a 32-row tile is useful. Even ideal weight-only intensity is just 2B/0.5625 = 28.4/56.9 ops per byte.

**Design.** In `npu/oxn/dsp/oxn_hmx_w8a8.c` keep the three-strip schedule (HVX combine s and expand s+2, HMX s+1), expanded VTCM footprint and scalar T0. Extend the Open-LLVM v73 skeleton behind a new epilogue capability. Write final QKV directly in head order. Pair matching gate/up strips before SwiGLU and next activation pack. Fuse residual add into the final store. RMSNorm must wait for the whole row, reduce in reference order, then scale and pack. Preserve every intermediate cast. Use `crates/image-npu/src/backend.rs` HmxWindow, WindowedRunner and Ticket with two bounded slots to prepare independent next weights. Drain before reusing either slot. Keep the existing W8 fallback and distinct packed identities.

**Two tracks.** Symmetric W4 group quantization gave roughly 6–7% relative RMSE and changed images. Keep it opt-in for images or private proposals. Bit equality to expanded W4 does not recover GGUF minima. For `crates/model/src/npu_prefill.rs` and strict verify fuse only the already qualified native path, compare every rounded output and fall back on mismatch. [Eight-lane exact Q4_K](WAVE21-EXACT-Q4K-HMX-AND-DOORBELL.md) was too slow. [Nanbeige M16](WAVE-HMX-WIDE-VERIFY-BATCH.md) fell 135.65→38.08 evaluated rows/s and missed full-row equality. No default low-B offload, no grouped MoE requantization or standalone seven-row HMX drafter.

**Gate.** Sweep M=1/8/16/32/64/512/1024/1044 for shared MiniCPM5, Qwen4 QKV, Nanbeige FFN and image projections. Include pack, DMA, queue wait, epilogue and readback. Test packing independent ready streams to 32 with private slots and zero deliberate wait. Target 1.2–1.5× over today's staged path and ≥10% whole-prompt or committed verify gain. Otherwise retain CPU. Transfer store fusion to Metal/SPIR-V without transferring the quantization.

#### Image budget shared by 2 and 3

512², seed 7, “A letterpress card reading OXE”, warm cache, six turbo steps, zero skips, 1,020 projections. W4 fast/turbo took 78.07/53.97 s vs W8 108.93/67.81 s. W8 turbo skipped once. Historical strict 2,144 s gives 39.72× for W4 turbo. Independent turbo repeats gave median 52.818 s and identical hashes. Use the instrumented 53.97 s trace alone for this budget.

| Exclusive seconds | Trace | First gate | Stretch | 100× budget |
|---|---:|---:|---:|---:|
| DiT HMX | 25.32 | 17 | 12 | 10 |
| Attention | 13.92 | 4.64 | 3.48 | 2.784 |
| Remaining wall | 14.73 | 13 | 9 | 8.6 |
| Total | 53.97 | 34.64 | 24.48 | 21.384 |

These are spending limits. **25 s buys 85.76×. 100× requires ≤21.44 s.** A 2.11× HMX improvement over W4 is needed for the stretch column, beyond the initial fusion target. Even deleting placement and input staging (1.33 + 1.07 s) leaves 12.33 s elsewhere. Trace text encoder 2.78 s, VAE 1.06 s and remaining block work separately. Profile row transforms and residual traffic before funding further fusion. Never overlap dependent QKV→attention→output or count an eliminated copy twice. Stop projecting sub-25 if any measured lower bound breaks the sum.

Keep group 64 in the encoder (128 duplicated lettering), 128 in DiT. Record cache 8.581 GiB vs 15.45 GiB W8 and turbo process peak 2.10 vs 1.77 GiB separately. Same-math changes must reproduce the PNG and intermediates. For relaxed changes use ≥30 fixed prompt/seed pairs with text, faces and geometry, OCR exact counts and blinded paired review. Reject lost lettering or majority preference for control. Prior turbo PSNR 12.50 dB and SSIM 0.728 against W8 demonstrate drift.

### 4. Oryon B=8–16 with a register budget

**Physics.** K=N=2048, one core, rotating up to 128 MiB. Q4_K effective panel GB/s at M=1/4/8/16 fell 31.66/14.80/8.35/4.77. Q8_0 gave 64.66/41.57/24.31/11.48. The numerator counts weights once. Q4_K M16 still produces 16×4.77/31.66 = 2.41× the rows/s of M1. Direct→hinted M1 Q4/Q5/Q6 fell 31.57→30.70, 25.17→22.32 and 25.79→22.87. Extra instructions or cache pressure on already predictable streams are plausible. These scans did not isolate the hardware prefetcher.

**Design.** In `crates/kernels-sys/csrc/` compare `oxe_vl_q4k.inc` wide-small, `oxe_vl_q5k.inc`, `oxe_vl_q6k.inc` and `oxe_vl_q80.inc` against new no-PRFM leaves beside `oxe_wave14_head_dense.S`. Start Q8_0 with four lane pairs × two output pairs, eight SMMLA accumulators, eight activation vectors, four weight vectors, four scale/convert temporaries. Reserve the rest for pipelining and ABI constraints. Then add shared K-quant unpack. Compare one 16-row pass with two 8-row passes and a K-block outer loop feeding two panels. Count repeated L2 reads. Q8_0 shows 62 vs 30 static SP vector accesses at 16 vs 8. Inspect actual loop spills and cycles before blaming the compiler.

**Gate.** Extend `crates/kernels-sys/tests/wave14/runner.rs` with 1/4/7/8/9/15/16 rows, cold/hot vocabulary and scattered experts. Preserve Q5 minimum subtraction per sub-block, Q4 per block, Q6 reduction order and exact logits. Demand ≥1.25× M8 and ≥1.5× M16 on a winning format, <2% M1 loss and ≥8% live committed gain on each enabled SKU. Check IQ4_XS separately in `crates/qwen4exp/csrc/iq4xs_decode.S`. Transfer to feature-probed Apple I8MM. Use rank 10 without I8MM.

### 5. Metal V3 verify and small-M SME2

**Baseline.** [Wave 5](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) won 16/16 HTTP and 14/16 decode comparisons against an earlier llama.cpp Metal run. MiniCPM5 summaries were 75.0 vs 87.5 and 80.8 vs 84.1 tok/s. A 2× sweep requires 175.0 and 168.2 there. The shorter summary accepted zero proposals across five passes. First bypass wasted draft work on that regime.

**Design.** Extend `crates/metal/src/lib.rs` Graph and `verify.metal::matrix_verify` (one SIMD group, eight rows × 16 outputs, K step 16). Keep packed weights resident, fuse unpack and the final per-channel bias/residual where ordering allows. Compare two eight-row groups to a shared 16-row tile. Chain norm→projection→activation→head in one command buffer with explicit data dependencies, write KV into tentative slots and expose only verified rows. Preserve full logits for sampling and fixed tie order for argmax. Compare to `crates/kernels-sys/csrc/apple_matrix.metal` panel8/16 and current CPU verify. A GPU target change needs independent backend qualification.

On M4 test `crates/kernels-sys/csrc/oxe_sme2_m4.S` existing 512-bit streaming leaves. Hold ZA across pack/dot/store with one caller-owned streaming boundary. Use FMOPA on FP32 router panels and SMOPA on signed integer subgroups with independent correction sums. Sweep M=1/2/4/7/8/16/32. Keep scalar or NEON tails. Reject changed reduction trees, casts or nonzero ULP deltas on the exact path.

**Gate.** Target ≥1.4× verify including command completion or ≥1.2× SME2 including packing, then ≥10% faster live decode. Compare each of 16 rows with fresh interleaved llama.cpp Metal runs at the pinned Wave 5 revision, same hashes and cache accounting. Claim a 2× sweep only at ≥2× on every row. Transfer Metal tiling to M1–M3 and Asahi with independent group widths.

### 6. Resident GDN state and locality-aware QSA

**Why.** [Wave 4B](V071-SNAPDRAGON-RESIDENT-HMX-WY-GDN.md) shared WY keys and moved Qwen4 prefill 335.1→335.2 tok/s. Grouping expert banks cut submissions about 40% but hurt CPU packing overlap. Target complete state traversals and waits. Paging above 65,536 cannot explain a 985-token edit.

**Design.** In `crates/qwen4exp/csrc/flash_fuse_gdn.inc` P3 and P4 surround separate GDN.33 for nt≤7. Assign each head's state stripe to one worker through conv update, normalized q/k, causal delta update and gated output. Preserve sequential double norm sums, tap order and per-token recurrence. Journal only touched state in a bounded speculative bank. Commit accepted prefix by replaying from a checkpoint when needed. For prefill keep `crates/metal/src/gdn.metal` WyBlock, gdn_gram and gdn_wy intermediates on device through the next consumer. Compare `crates/qwen4exp/csrc/chain.metal` separately. Never substitute a reassociated WY tree for a scalar strict reference.

In `crates/qwen4exp/src/qsa_shared_scan.rs` compute the union of QsaSharedIndexScan selections, retaining each branch's SelectedPool order. Feed `qsa_kv_pager.rs` MissRef/CoalescedRun through a bounded shared gather, scatter by logical index before reduction. Integrate with `crates/qwen4exp/csrc/flash_fuse_attn.inc` and `crates/qwen4exp/src/vk_qsa.rs` VkQsaPending. Transfer the same scatter map to Metal or SPIR-V arenas.

**Gate.** Profile nt=1/7/8/16 and full prefill at 985, 5548, 65,535 through 65,537 and 128K contexts. Vary branch overlap 0/50/100%, warm and evicted pages. Count bytes, waits, faults and replay cost. Target ≥1.3× recurrence or ≥2× gather at high overlap and ≥8% wall gain. Reject any changed selected ID, tie, recurrent bit, KV or rollback result.

### 7. Schedule macOS dense image, text and speech work by shape

**Evidence.** In the scout at M1024 W8, Qwen3-VL-8B 4096→12288 took 8.887 vs 18.269 ms (2.06×), Ideogram 4608→12288 took 10.932 vs 20.553 ms (1.88×), klein 12288→3072 lost 25.303 vs 13.945 ms. Fish Speech S2-Pro-shaped M128 2560→9728 took 0.652 vs 1.315 ms. These are projections. Median concurrent dense gain was 1.66× over serial independent calls. At M128 3072² FP16 it was 1.02×. Core ML plan preference and overlapping host calls do not prove device occupancy.

**Design.** On 1913bb5 use `crates/oxe-ane/src/macos.rs` Resident::projection and prefer_ane, `mil.rs` and `coreml.mm`. Preload public CPUAndNeuralEngine models by digest, shape, precision, layout and OS. Reject unwanted compute plans. Compile outside requests (median dense compilation 135.4 ms). CPU/SME2 packs one ready tile while ANE and Metal consume disjoint immutable inputs. For a shared dense layer split independent output channels with no K reduction. At the Qwen3 measured rates start near 67% ANE and 33% Metal, benchmark 0/25/50/67/75/100%. Join before any cross-channel norm or attention. The linear ideal is 1/(1/8.887 + 1/18.269) = 5.98 ms. Refit smaller shapes including join and contention.

Use `crates/qwen3-te/src/lib.rs`, `crates/image-dit/src/ideogram46.rs` and `types.rs` for text and DiT geometry. Keep FLUX.2-klein down projections on Metal. Prefer whole independent image tiles or requests if split weights duplicate memory. In `crates/audio-realtime/src/s2.rs` compare Matrix against batched conditioning FFNs on ANE while Metal handles an independent image or target. Keep causal single-frame work local. Never wait to fill an audio batch.

**Gate.** Require ≥1.25× complete block vs fastest solo and ≥1.15× job throughput vs both a single queue and two Metal queues. Measure first audio, p99 frame deadline misses, real-time factor, image quality and cold readiness. Reject additional underruns. Max scout ANE relative L2 was 0.001689 vs FP32. Exclude changed arithmetic from strict targets and prompt prefill. Transfer the shape table protocol to Linux H14, never its timings.

### 8. Scale pure-Rust Linux H14 with a measured time budget

**Reconcile the numbers.** At M7 D2048 the current note gives 0.3997 ms vs 2.360 ms single-thread CPU and 9.558 ms padded Vulkan (5.90× and 23.91×). At M256 D2048 it gives 0.9608 vs 83.766 and 10.469 ms (87.18× and 10.90×). The 13.9× comparison is M256 D1024, 6.022/0.4344. Rebenchmark against optimized parallel CPU and resident native-M Vulkan. Replacing 4,096 single-row submissions at M256 D1024 already cut 1,173.924 to 0.4344 ms. That historical baseline is retired.

**Physics.** At M256 D2048 the 2.14748 GFLOP projection needs ≤268.44 µs for 8 TFLOP/s and ≤178.96 µs for 12. Packed work currently takes 729.52 µs, requiring 2.72× or 4.08× even with free host copies. Removing the entire 231.28 µs interval difference cannot do it. FP16 weights plus input and output total 10,485,760 bytes, ≥104.86 µs at 100 GB/s. Ideal W8 weights with FP16 I/O need ≥62.91 µs before metadata. Compression alone saves only 41.95 µs at peak bandwidth.

**Design.** On 1e38a9f extend `crates/oxe-ane/src/lib.rs` Program and `hwx.rs::h14` Task emission. Keep the staging transpose, spatial rows, full K and disjoint full-pitch outputs. Current M256 uses two 512-column tasks at D1024 and eight 256-column tasks at D2048. Sweep smaller safe tiles first, vary row blocking 32/64/128/256. The unsplit D1024 attempt timed out. Do not repeat it. Fuse 2/3/5 dependent 1×1 layers into one HWX program with alternating intermediate surfaces, explicit task dependencies and identical FP16 layer boundaries. Measure one layer and amortized useful chain throughput separately. Where supported retain staged inputs across independent gate/up branches.

Treat W8 as a separate format experiment. Require a documented, reproducible layout, scale, palette and rounding contract, deterministic unpack into `emu.rs` and endpoint tests before device use. No such contract was established. Retain FP16 otherwise.

**Gate.** Repeat the 18-shape harness `crates/oxe-ane/examples/h14_bench/main.rs`, 100 warm calls per shape, then 1,000 mixed calls, p95 and bytes per task. Require ≥4 TFLOP/s packed before pursuing 8 then 12, at least 2× inclusive chain speed vs separate resident calls, no resets and bounded memory. Compare each layer with Emu and independent FP32. All 1,800 prior calls repeated bits, but random M256 D2048 max error was 0.03125. Keep proposals and relaxed media only. Transfer graph fusion to Core ML with independent numerical gates.

### 9. Three-engine speculative pipeline and Linux DMA-BUF handoff

**Live constraint.** M4 Pro five-request CPU Q4_K draft 10.564 s / 68.43 tok/s beat W8 ANE 11.866 s / 60.67. CPU BF16→FP16 ANE improved 13.896→11.764 s and 50.80→60.28 tok/s, accepted 257→389, cost +0.64 GiB peak and +4.31 s readiness. At 2.132 s saved per five requests the startup tax takes just over ten similar requests to recover vs BF16. There is no break-even vs Q4_K at these rates. All 28 speculative messages matched plain on a CPU target. Only five FFNs ran through Core ML. Five square M8 W8 projections in 254 vs 818 µs (3.22×) omit attention, taps, norms, residuals, head and sampling.

**Proposed dependency graph.** Extend `crates/model/src/dflash.rs` apple_ffn and `crates/oxe-ane/src/macos.rs` Resident::draft_ffn. For each checkpoint validate layer count, width, masks and tap layout. Test a five-layer bucket with seven proposals plus seed where supported. Do not force DSpark into DFlash2 geometry.

1. CPU snapshots committed generation g, immutable target taps, prompt position and proposal RNG. Give the draft private KV and an epoch. Prefer exact SAM copies when available.
2. ANE runs compatible groups of norm→QKV→masked draft attention→residual→gate/up→SiLU×up→down→residual for layers 0…4. Include required context injection at its model-defined location. Start with fused FFNs, add operators only if supported and placed. Compare split attention on CPU/SME2 including every transfer. CPU computes the proposal head and retains q when sampling.
3. Metal verifies A(g) only after receiving A's proposal. Concurrently ANE drafts B(h) from another committed sequence or executes ready image/audio work. CPU handles B's packing and prior completions. On one stream, allow speculative next-block work only with all necessary taps available in a private branch. Otherwise serialize. No future verified taps can be inferred from a guessed token.
4. CPU commits the accepted prefix plus target correction or bonus. Publish KV and recurrent state once, invalidate stale epochs, discard dependent child work after rejection, drain in-flight buffers before reuse. Measure discarded work against the serialized path. Strict relies on unchanged target bits and the admission contract.

**Linux implementation.** Keep target-owned Vulkan state in `crates/gpu/src/llm.rs` Resident and use `crates/gpu/src/spirv_jit.rs` Shader/Op for SPIR-V 1.6 conversion. In `crates/gpu/src/resident.rs` reuse Gpu::alloc_buffer export checks for dedicated activation buffers only. Existing export_kv is precedent for export, never permission to share mutable target KV. In `crates/oxe-ane/src/drm.rs` Device::with_surfaces and Resident::submit currently use mapped Bo and synchronous EXEC. Prove DRM PRIME import, valid binding, alignment, pitch, memory type and coherency for both directions first.

Use two bounded activation slots with single-writer ownership. Vulkan releases to external ownership after conversion, signals completion, DRM waits before reading, completes before Vulkan reacquires. Test explicit sync-file interchange where supported, otherwise host wait on both completions. Keep file descriptors and mappings alive through drain, synchronize CPU access, quarantine failed submissions. Compare sentinel patterns and generation IDs across 10,000 alternations including cancellation. On unsupported import or sync, retain bounded mapped copies. Report zero-copy only after tracing absence of staging copies. A format-conversion pass still costs bandwidth.

**Gate.** M2 independent 11 ANE + 1 Vulkan D2048 calls took 22.519→14.071 ms (1.60×), aggregate 1.831 TFLOP/s below solo ANE. M4 draft pairs reached 1.49×. Test both engines against fastest solo, dual GPU and serialized schedules. Require ≥1.3× mixed throughput, ≤5% p95 foreground penalty, ≥10% lower handoff time for interop. For single-session drafting require full draft <2 ms and ≥10% lower wall vs default CPU draft, including readiness amortized over declared session length. Reject strict Vulkan promotion until the [M2 MiniCPM5 token-three discrepancy](APPLE-SILICON-MLX-ASM-VULKAN-BLUEPRINT.md) is explained and the backend qualifies.

### 10. DotProd-only M1 through M1 Ultra

**Design.** With DotProd present and I8MM absent, specialize the paired verify path beside `crates/kernels-sys/csrc/oxe_wave14_head_dense.S`, `oxe_vl_q4k_decode_asm.inc` and `oxe_vl_q6k_decode_asm.inc`. Existing single-row SDOT is the control. Decode packed nibbles or Q6 high bits once for two output rows × two activations. Maintain four independent SDOT chains, interleave next loads, keep integer subgroup sums separate until the reference float conversion. Compare temporal LDP and LDNP with no new hints. Use the same minimum corrections, reduction sequence and scalar tails. Inspect emitted instructions for accidental I8MM, BF16 or SME2.

**Gate and transfer.** Compare B=1/2/4/8/16 at K=2048/4096, hot head and streams larger than cache, P-core only then mixed cores. Target ≥1.2× paired throughput with zero output bit changes and no single-row loss. Benchmark native Metal V3 and ANE tiny controls per SKU before selecting any offload. Transfer the fallback to M2 with I8MM disabled for testing. Neither that test nor macOS CI certifies M1 speed. Keep this unshipped until native M1 data exists.

## Parallel execution and release decisions

Hardware roles follow the four requested machines in order. Verify chip and RAM at start. Each column runs independently. No timing during builds or competing benchmarks on the same machine.

| Wave | 12-core Elite laptop · 32 GiB | 8-core Plus mini PC · 32 GiB | M4 Pro · 48 GiB | M2 Linux laptop · 16 GiB |
|---|---|---|---|---|
| 1 · v0.7.2 baseline | Reproduce 1, pin models, instrument image trace and 4 | Calibrate RPC and resident controls, replicate 4, audit v73 T0 | Re-run 16 rows, isolate margin vs pruning, profile 5 and 7 | Reproduce 8 and native-M GPU control, isolate attention divergence, probe imports |
| 2 · v0.7.2 candidates | Paired 1 and 2, measure 6 under rollback | Sweep 3 and Adreno 2, cross-check Elite winning leaves | Gate 1, 5 and 6, compare 7 vs dual Metal | Gate 8 chains and 9 copied handoff, exercise 10 fallback |
| 3 · v0.8.0 integration | Repeat complete image budgets and full tier matrix | Independently repeat image, tier and service gates, qualify each SKU separately | Test 7 and 9 with real weights and mixed clients, repeat full matrix | Test 9 import vs copies and concurrent speech/image with Vulkan, enforce RAM cap |

Run macOS build, Clippy and tests on GitHub Actions macos-15 when local macOS is unavailable. Require a separate native M1 qualification run for 10. Stop individual experiments at their gates. Ship passing paths independently behind per-shape eligibility. Keep controls available.

### Release scorecard

1. **Freeze inputs.** Use [M4 request definitions](V071-MONOTONIC-FAST-TURBO.json), `tools/lab/macos/tiers.py` and the c3a32ec `tools/lab/snapdragon/bench.py` manifest checks. Hash all shards, sidecars, draft, tokenizer, skeleton, binaries and requests. Never glob the first shard. The community Q4_K_M reproduced 19.6 plain / 33.2 strict warm vs UD-Q4_K_S 30.8 / 107.5 in quick controls. Require all 40×256 Qwen4 experts prewarmed where that configuration fits. Reject partial residency as a matched control.
2. **Complete the matrix.** Greedy, thinking off, context 16,384, depth seven, one sequence. MiniCPM5 Q4_K_M DSpark, Qwen4 UD-Q4_K_S BF16 DFlash2 and Nanbeige Q6_K Q4_K_M DFlash2 each run summary, prose, code, cold edit and immediate fully cached warm edit, plus MiniCPM5 long summary. Output caps 64/128/160/192/192 and 64. Add the missing six rows on Snapdragon. Record whole uncached prefill, TTFT, decode, wall, cold+warm pair, accepted/proposed, actual verify rows, cache counts and first divergence. Keep fresh and persistent history separate.
3. **Prove ordering.** Run at least 12 paired blocks balancing all six tier orders and alternating candidate/control. Rotate model order. Restart per model/block and isolate tier histories. Publish raw samples and paired median ratios with simultaneous 95% lower confidence bounds by resampling whole blocks and correcting across both adjacent comparisons and all workloads/devices. Extend inconclusive runs under a predeclared fixed confirmatory sample size. Require both bounds >1 on every row for each claimed device. Ties, tolerance and slowing strict fail. M4 starts at 5/16 ordered medians, 11/16 under the old tolerance. Elite must also recover Qwen4 ≥30 plain warm, ≥124 strict cold and ≥139 strict warm vs 29.8/102.6/87.5.
4. **Prove usefulness.** Require 100% same-backend strict token, message, reasoning, finish and usage matches plus the numerical and cache gates. Preserve timed fragments separately. Run complete LRU implementations, rename edits with build and semantic tests, square functions and schema-validated tool calls including negative cases without invoking tools. Require 100% valid and correct on the frozen suite across tiers. Prior nine JSON and nine square successes plus 21 compilable imports cannot certify complete code. No universal validity claim.
5. **Protect resident service.** Record cold readiness, RSS/VmHWM or Darwin wait4, device and CMA allocations, cache disk, swap, idle CPU and p50/p95 tokenizer, chat, direct HTTP, SSE and proxy overhead. Target <1 ms median and <3 ms p95 added service time, ~0% idle over 60 s and zero swap under MemorySwapMax=0 on Linux. Compare Elite speculative peaks 11.14/22.05 GiB and M4 10.28/21.64/5.61 GiB by model against matched baselines. Reject >5% peak growth for defaults or any budget breach. Preflight checked sizes and bounded queues including pinned, mapped and duplicate weights. Skip oversized models on 16 GiB.
6. **Protect the device.** Reserve at least one command slot (hot slabs ≤ `oxn::MAX_SLOTS - 1`), validate expanded VTCM, DMA and worker scratch. Require zero HVX in audited T0 driver functions when workers own all units. Keep HMX clock hints best-effort. Drain and SIGTERM FastRPC owners with clean shutdown grace. Stop on reset, leak or failed drain. Use only the open toolchain and public system interfaces. Keep SDK material and generated skeletons out of tree. Require `python3 -I tools/ci/scan_tree.py` with zero findings.

**Release decision today.** The evidence supports testing the replay fix immediately. It leaves monotonic tiers, 2× decode across all rows, sub-25 s images, native M1 gains and default ANE routing open. Publish a new result only with immutable raw evidence, the winning configuration and its losing controls.
