# M4 Pro night lab · SME, expert assembly and GDN scheduling

**Keep the current defaults.** The experimental Q4_K/Q5_K schedule made the code prompt faster in every pair, with a 13.2% median gain. It gave up 1.8% on prose and 2.6% on sampling. Warm edit varied more across processes than the difference between medians. The server changes are confined to a lab patch. No model policy, strict-mode behavior or cache identity changes.

## Live strict results

Medians of three fresh processes per arm. Rates are tokens/s. Prefill is whole-prompt throughput and decode is the server's predicted rate. Peak RSS is per process. [Raw runs and hashes](V090-NIGHT-M4-PRO-ASM-SME-FORTRAN.json) include request wall times.

| Workload | Main | Expert patch | Change |
|---|---:|---:|---:|
| 4,096 prefill | 392.91 | 392.14 | −0.2% |
| 16,384 prefill | 423.88 | 409.49 | −3.4% |
| Prose | 66.61 | 65.39 | −1.8% |
| Code | 61.09 | 69.16 | +13.2% |
| Edit | 69.85 | 70.82 | +1.4% |
| Warm edit | 145.93 | 144.95 | −0.7% |
| Sampled prose | 80.38 | 78.31 | −2.6% |
| Peak RSS, GiB | 20.479 | 20.422 | −0.057 GiB |
| Idle CPU | 0.00% | 0.00% | 0 pp |
| Greedy requests matching plain | 18/18 | 18/18 | |

The previously reported 72.49 prose and 162.27 warm edit rates were higher than any repeat here. Plain decode reached 27.41 and 25.50 respectively. The live comparison uses this session's control. In particular, 4K was first after startup and includes cold work. Dynamic draft counts on code were 98, 97, 109 on main and 88, 88, 93 with the patch. The difference in speculative work limits attribution of the code win to faster instructions. Three pairs do not establish a general speedup.

## Which CPU loops were hot?

The four leading arithmetic families in the short fixed-width verification probes were Q8_0 projections, Q6_K projection/head, fused gate/up and Q5_K down. Their order changes with width. Singleton decode used oxe_w4_decode8, oxe_w12_q6, oxe_w10_gu4 and oxe_vl_q5k_1lane_impl. Wider verification moved to oxe_vl_q80_run, oxe_vl_q6k_run_wide_small, oxe_gu_panel and OxeQ5 tile specializations while still spending time on singleton routes.

| Control sample | Q8_0 | Q6_K | Fused gate/up | Q5_K | GDN | QSA | Expert pool / fuse barriers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default prose | 1522 | 401 | 284 | 780 | 299 | 42 | 2432 / 432 |
| Warm edit | 626 | 255 | 286 | 307 | 121 | 53 | 2185 / 618 |
| T=1 | 1965 | 683 | 587 | 574 | 69 | — | 2921 / 1106 |
| T=4 | 1770 | 720 | 937 | 1075 | 158 | 72 | 2022 / 1152 |
| T=8 | 1929 | 882 | 1584 | 1438 | 355 | 113 | 1367 / 1009 |
| T=25 | 2945 | 999 | 1550 | 1385 | 526 | 390 | 558 / 732 |

These are selected leaf counts from macOS sample across threads, including only symbols above the report threshold of five observations. A dash indicates no qualifying match. Rank within a row. Counts are neither percentages nor elapsed times. Prose covered repeated requests including prompt work (3 s at 2 ms), warm edit 1 s at 1 ms. Both were separate from the timed runs. Prose also had 337 other Q4_K observations, ahead of GDN and gate/up. Native MTP step and top-k appeared in call stacks. Shared worker leaves cannot reliably assign all dense time to blk.40. Q6 counts do not establish that certified plane search was active. QSA includes union attention, QK and PV. GDN includes the slab and replay leaves. Short prefixes underrepresent long-context attention. The barrier counts include waiting for other workers, so removing a barrier would not necessarily recover that time.

The fixed-width samples shared a separate diagnostic engine build with the same weights and eight workers. The control repeatedly called full-logit linear verify and commit at each width (2 s at 1 ms), without the adaptive draft walk. Eleven preceding verify calls had median times of 107.69, 27.74, 61.75 and 119.71 ms respectively. The first width started immediately after opening the model and includes cold effects. These are diagnostic timings on growing contexts.

**Full-vocabulary parity** used a reset, the same 44-token prose prefix and the first T tokens of the edit prompt for each width. Main and patch matched bytewise on 38 × 248,320 finite FP32 values (9,436,160 total, 0 ULP). This checks a controlled target graph comparison. The 18/18 HTTP result checks speculation against plain decoding. Neither establishes cross-backend accuracy or KL against independent FP32 and llama.cpp references. No backend or model default is being enabled.

## SME result and its limits

The machine reports FEAT_SME, FEAT_SME2, FEAT_SME_I16I64, SME_I8I32, SME_F32F32 and SME_B16F32. RDSVL returned 64 bytes. Apple Clang accepted armv9.2-a with +sme, +sme2 or +sme-i16i64. It rejected +sme-f32f32 as a separate architecture option. Production already has SME code in oxe_sme2_m4.S. This prototype uses one ZA.S tile with eight SMOPA instructions per 16 × 16 × 32 dot. It saves the nonvolatile D registers across streaming mode changes. Repeated SMSTOP/SMSTART pairs inside a leaf cost 10.98 ns per pair, including loop overhead. That is a throughput estimate for adjacent switches.

All tables below use medians of three process medians, each over eleven timed batches with a warm call before each batch. Measurements are single-caller and cache-warm. Effective GB/s counts logical bytes divided by elapsed nanoseconds. It does not measure off-chip traffic. The NEON comparison uses SMMLA on two rows by two tokens with row-major operands. Accelerate uses SGEMM on the same integers represented as FP32. Every active output matched a scalar integer dot exactly.

| T | 16 rows, NEON / SME / Accelerate ns | 512 rows, NEON / SME / Accelerate ns | 512 rows, useful GOPS in same order | Effective GB/s NEON / SME |
|---:|---:|---:|---:|---:|
| 1 | 8.14 / 20.51 / 56.04 | 224.75 / 262.13 / 833.58 | 146 / 125 / 39 | 82.2 / 70.4 |
| 4 | 14.00 / 16.61 / 96.50 | 433.83 / 239.67 / 1093.46 | 302 / 547 / 120 | 56.9 / 103.1 |
| 8 | 28.00 / 17.06 / 192.71 | 864.63 / 239.67 / 1549.75 | 303 / 1094 / 169 | 38.2 / 137.8 |
| 25 | 91.66 / 27.49 / 209.13 | 2818.63 / 458.67 / 2353.67 | 291 / 1786 / 348 | 24.3 / 149.1 |

The 512-row case shares one streaming boundary over 32 panels. Useful operations are 2 × rows × T × 32. Logical bytes are 32 × (rows + T) + 4 × rows × T. SME pays for padded stores inside the timer. The numerator excludes padding. The first 16-row T=1 SME process took 89.70 ns, illustrating sensitivity to scheduling. Nothing here pays for conversion to four-byte groups across channels, reorders the tile output for consumers, combines Q8_0 scales or handles Q4_K minima. The next useful test would include that work and compare against the production packed multi-lane implementation. The isolated 6.15× at T=25 cannot predict a decode gain.

## Fused expert microbenchmark

One deterministic synthetic Q4_K gate/up pair, each 512 × 2048, feeding two Q8_K blocks per lane into 2048 × 512 Q5_K down. T=25 is split into 16+9 for gate/up and 8+8+8+1 for down. This deliberately exercises the same expert across lanes. Real routing scatters tokens across experts. The packed intermediate and FP32 output matched byte for byte across all six processes. Each cell shows main → patch.

| T | Gate/up µs | Down µs | Gate/up kcycles | Down kcycles | Gate/up GB/s | Down GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.36 → 28.02 | 23.89 → 23.31 | 113.63 → 113.39 | 94.50 → 94.34 | 41.59 → 42.09 | 30.17 → 30.92 |
| 4 | 72.06 → 70.61 | 47.76 → 47.74 | 287.72 → 285.11 | 193.12 → 192.85 | 16.37 → 16.71 | 15.09 → 15.10 |
| 8 | 122.83 → 123.26 | 82.39 → 81.41 | 496.52 → 498.53 | 329.25 → 328.95 | 9.60 → 9.57 | 8.75 → 8.85 |
| 25 | 392.28 → 384.96 | 267.76 → 267.42 | 1566.56 → 1556.83 | 1082.05 → 1081.25 | 3.01 → 3.06 | 2.69 → 2.70 |

Count unique weights once (1,179,648 and 720,896 bytes), even across splits. Cycles are process-wide Darwin ri_cycles deltas divided by calls, including amortized counter overhead. Singleton Q5 uses a different leaf and serves as a noise check. The small and mixed changes are consistent with a scheduling adjustment of limited value.

## GDN, triangular solve and Q6_K

Neither gfortran nor Flang was installed. No compiler package was installed and there is no Fortran timing or disassembly claim. Clang -O3 got restricted pointers, explicit FMA and a 128-float row. The disassembly still showed a range check before a vector path with paired loads, separate FMUL and FMLA. The hand version interleaves four vectors of state and key loads. Both apply decay before the fused update. The GDN case replays supplied deltas over one 128 × 128 slab. The WY case solves a synthetic unit lower triangular system with 128 right-hand sides using the same row leaf. Timings include the initial copy. T=1 WY is copy only. Neither case times the complete recurrent graph or a Metal solve.

| T | GDN Clang / asm ns | WY Clang / asm ns | Q6 refinement original / trial ns | Q6 cycles original / trial |
|---:|---:|---:|---:|---:|
| 1 | 1560 / 1566 | 5.50 / 5.50 | 36.46 / 36.50 | 149 / 149 |
| 4 | 3759 / 3737 | 54.92 / 54.67 | 145.71 / 145.96 | 590 / 591 |
| 8 | 6829 / 6819 | 229.17 / 229.75 | 293.75 / 291.50 | 1179 / 1180 |
| 25 | 19726 / 19654 | 2196.33 / 2118.00 | 910.42 / 913.63 | 3683 / 3696 |

All compared FP32 buffers were bit-identical for these fixtures. Q6 counts T successive calls to the same cached row. At 1,680 unique weight bytes per row the T=1 logical rate is 46.08 → 46.03 GB/s. The scale and prefetch change gives no consistent cycle saving.

## What ran

The [control](https://github.com/oxstack/oxe/commit/e71461eda40000093c9227f09175dd5d035081d9) and that same tree with only [experts.patch](../../tools/lab/m4-night/experts.patch) used Rust 1.100.1 release, Apple Clang 21.0.0, the same existing pinned ggml archives, macOS 27.2.1 and a 12-core M4 Pro (8P + 4E, 48 GiB). The [receipt](V090-NIGHT-M4-PRO-ASM-SME-FORTRAN.json) identifies both binaries, patch, requests and token streams by SHA-256. The patch is inert until explicitly applied to a disposable checkout.

Qwen4-35B-A3B-UD-Q4_K_S had a 100% resident 18.06 GiB R4 expert allocation. Its sidecar lists 32 Q4_K and eight IQ4_XS gate/up layers, all 40 down projections Q5_K. There are no routed Q3_K or Q6_K layers to time on this file. The model uses the Q6_K output projection. The selected expert kernels work on eight-row interleaved weights. R4 is the sidecar name.

One fresh plain reference disabled speculation. Six fresh speculative processes used native blk.40 depth three (16,384 draft vocabulary) and default SAM. The order was A B / B A / A B. A is main, B is the lab patch. Context 18,432, ubatch 2,048, eight decode and eight batch threads, Metal auto, one sequence, no idle reprefill, fresh cache directory per process. All used strict mode. A release rebuild separated the first A and B. The machine was shared and clocks were uncontrolled.

Each process started at HTTP health and ran the same tokenized requests in order. Both long prompts generated 64 tokens. Prose was 44 → 128, code 53 → 160, edit 985 → 192. Warm edit reused exactly 985 tokens. All other requests reported zero cached tokens. Sampling used the 44-token prose prompt, seed 42, temperature 0.6 and 48 output tokens. Greedy comparisons check the token ID digest, length, stop type and request hash. A single seeded sample cannot validate a distribution. Peak RSS comes from wait4, idle from the change in process CPU time over three seconds after settling for two seconds. A displayed zero is bounded by the resolution of ps.

## Release disassembly

I used Xcode llvm-objdump -d with +i8mm,+dotprod,+sme on release objects and otool -tvV on the lab executable. Static counts include every branch in a symbol. They do not count executed instructions.

| Symbol | LD1 A → B | LDP A → B | SMMLA both | Q-register loads/stores addressed via SP, both |
|---|---:|---:|---:|---:|
| `oxe_gu_panel<2>` | 18 → 2 | 64 → 96 | 104 | 110 |
| `oxe_gu_panel<4>` | 8 → 0 | 79 → 95 | 100 | 125 |
| `oxe_gu_panel<8>` | 8 → 0 | 176 → 192 | 200 | 231 |

The fused panels in oxe_shim.o include Q4 and Q6 paths and explicit scratch arrays. Stack references alone cannot distinguish spills from those arrays. Splitting four-vector LD1 into two independent LDP and a pointer add did not remove stack traffic. The singleton oxe_w10_gu4 in oxe_wave2.o still contains 256 SDOT and 91 LDP. Its change separates pointer advancement from the load pair. Q5 moves a bias load into the final SMMLA chain after the last use of v20. The floating-point folds stay in order. Source dispatch goes through qwen4_experts.rs and kernels-sys, so a graph width does not imply every expert sees that many lanes.

The separate Q6_K experiment changes only the refinement leaf. The original oxe_plane_refine has 16 SDOT and eight LDP, no vector stack accesses and no PRFM. The interval pass already prefetches. The trial moves scale widening and EXT between dots and adds streaming hints for the next activation and low plane. This measures eight blocks per row with synthetic partial sums. It excludes interval scans, certification, selection and MTP drafting.

## Reproduction

From the repository root on an SME-capable M4, use the [lab directory](../../tools/lab/m4-night). The scripts use temporary build directories. Keep OpenMP_ROOT unset. The live driver needs the v0.5.18 tag for workspace_sam.rs, the v0.7 prompt templates, the two local model shards, resident sidecar and an unused loopback port 19963.

```sh
lab=tools/lab/m4-night
"$lab/run.sh" /tmp/night-disassembly.txt
"$lab/experts.sh"
# In a clean disposable tree at e71461ed with the lab directory copied in,
# OXF_GGML_PROD set to the pinned libraries and OUT an existing scratch directory
export RUSTUP_TOOLCHAIN=1.100.1
cargo build --locked --release -p server --features flash
cp target/release/oxe-server "$OUT/base"
git apply "$lab/experts.patch"
cargo build --locked --release -p server --features flash
cp target/release/oxe-server "$OUT/trial"
python3 "$lab/live.py" "$OUT/base" "$OUT/trial" "$MODEL" --probe-ids "$OUT/ids" > "$OUT/runs.jsonl"
```

The live replay script reconstructs the fixed inputs from source. The timed series reused the Wave 3A input IDs. Compare request hashes before comparing rates. To reproduce the diagnostic build, append probe.rs to crates/server/src/qwen4_engine.rs and copy driver.rs to crates/server/examples/night.rs in each disposable arm. Build with the same cargo command plus `--example night`. Run each example in a separate scratch directory with absolute paths to the first shard and a whitespace-delimited ID file (prose followed by edit). Pass a third argument to profile the control. Compare width-*.bin bytewise. Neither helper is linked into either timed server.
