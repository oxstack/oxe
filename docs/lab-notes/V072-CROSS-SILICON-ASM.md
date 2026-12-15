# v0.7.2 cross-silicon investigation on Snapdragon X Elite

**Preview results.** Preserving the opening of a copied edit restored exact draft acceptance on all six relaxed MiniCPM5 warm replays. Together they accepted 1,111/1,111 proposals, up from 1,013/1,478. The proposed assembly prefetch slowed all three tested decode kernels and stays out of the runtime.

## MiniCPM5 with DSpark

Three fresh-process passes per build. Cold and warm columns show median decode tok/s. Pair time is the median of the three per-pass sums of cold and warm HTTP wall time, in milliseconds.

| Tier | Cold main | Cold trial | Warm main | Warm trial | Pair main | Pair trial |
|---|---:|---:|---:|---:|---:|---:|
| Strict | 59.22 | 58.24 | 171.13 | 212.48 | 6,294 | 5,766 |
| Fast | 69.18 | 55.76 | 133.25 | 178.98 | 5,874 | 5,939 |
| Turbo | 67.48 | 66.59 | 88.35 | 210.00 | 6,467 | 5,331 |

Warm fast rose 34.3% and warm turbo 137.7%. **The speed ordering remains unresolved.** Strict also moved 24.2% without a strict-path change. Even with perfect acceptance, trial warm fast ranged from 110.2 to 214.8 tok/s. Fast paid for more cold verification and the combined pair took 1.1% longer. The turbo pair took 17.6% less time. Three passes cannot separate all scheduling and thermal effects. The consistent improvement is the removal of speculative mismatches.

Peak VmHWM across the paired servers was 11,131,600 KiB on main and 11,103,268 KiB on trial. All processes recorded zero swap. All 12 strict responses across both builds matched the corresponding six plain references. All 18 trial edits, including relaxed requests, returned the same content SHA-256 as plain, `dddce8f9d5d9f73fb148791fa96f922b915b9771287aa0680a98cd7d5aa5b3f8`. The relaxed matches are specific to this workload.

### Why replay slowed down

The six request SHA-256s match the [M4 Pro study](V071-MONOTONIC-FAST-TURBO.json). The M4 Pro returned the same content (`ded9c1ed…`) on every MiniCPM5 edit and accepted 186/186 on every warm run. On Yoga, plain and strict returned `dddce8f9…`. The response begins with a restatement of the rename, then spends much of its 192-token allowance explaining occurrences of the identifier. The benchmark measures replay speed. The model had yet to finish the refactor at the token limit.

The wide DSpark probe in `crates/server/src/generate.rs` starts greedy relaxed decode with full verification. A six-token opening echo or verified copy originally extended full verification by 64 tokens. A long gap could put the cold response back on a pruned target. A warm request starts with clean prompt KV and can draft from that earlier response, but its exact copy verifier must reject mismatches. In baseline pass one the re-tokenized fast and turbo cold responses shared 151 and 98 initial tokens with strict. Both warm responses returned to the strict hash. Full prompt hits did not imply full draft acceptance.

The server now keeps full verification through at least position 256 when it sees copy evidence during the opening probe on a wide SAM-enabled DSpark router. A later match cannot shorten this window. Afterward the normal rolling 64-token rule applies. An unconfirmed probe still expires after the block covering 16 tokens. The experiment did not sweep the 256-token floor. An ordinary reply that echoes the question may lose pruning benefits. Requested-tier KV taint, prompt prefill, sampling and strict decisions are unchanged.

The macOS-only dense short-verify exception in `oxe_engine.rs` targets DFlash2. It does not select MiniCPM5 DSpark. The archived M4 run used different prefill hardware and interleaved other requests. The evidence cannot assign the first cross-backend logit difference to a particular instruction.

## Ideogram 4.6 W4A8 baseline

Three fresh processes ran the main image-flow job with a warm packed cache, the isolated v73 W4-capable skeleton, turbo, 512×512, seed 7, and “A letterpress card reading OXE”. The six-step runs had zero skips. They took 54.537, 52.818 and 52.478 seconds, median **52.818 s**. Peak VmHWM was 2,149,712 KiB and process swap was zero. All PNGs had SHA-256 `2d5e10358ad8ef1de50570f90cfc68923266355f970627f97622a43be59b3586`. This verifies repeatability of turbo only. A separate 76.306 s run overlapped compilation and was excluded before the three timed passes. No image code changed. The sub-35 and sub-25 second targets remain open.

## Reproduction and controls

[Raw runs, instruction counts and hashes](V072-CROSS-SILICON-ASM.json) cover an X1E-80-100, 12 cores, Linux aarch64, 32 GB class, Hexagon v73. The baseline was [0027cf0](https://github.com/oxstack/oxe/commit/0027cf0ee6ce1fc57d9ff3f70ed4f040eed8492d). Both server builds used `cargo build --release --locked -p server --features flash-npu-device` and the repository Oryon target. All HTTP requests used loopback, one sequence, 16,384 context, device prefill, no idle reprefill and seven maximum draft tokens for speculation. MiniCPM5-15B-A2.5B Q4_K_M used DSpark and ubatch 4096. Qwen4-35B-A3B UD-Q4_K_S used DFlash2 BF16, ubatch 2048, with all 256 experts warm on each of 40 layers.

Use `request_body` in [tiers.py](../../tools/lab/macos/tiers.py) with the [X Elite manifest](V070-X-ELITE-SHOWCASE.json) edit template and the first 3,200 characters of `crates/server/src/workspace_sam.rs` from v0.5.18. Set `slice_chars` from the manifest's `slices.edit`. Use the same per-tier session header for both requests. Greedy, thinking disabled, nonstreaming, 192 output tokens. Cold disables prompt reuse, warm immediately repeats with all 983 MiniCPM5 or 985 Qwen4 input tokens reused. Time decode from `timings.predicted_per_second` and wall time separately. Each median uses three unrounded samples.

Restart MiniCPM5 between paired passes. Run strict/fast/turbo, fast/turbo/strict, then turbo/strict/fast. Run main first on passes one and three and the candidate first on pass two. Within each server process, re-tokenize the cold output through `/tokenize` before replay to locate content differences. Those extra calls are outside the wall timings. The separate plain reference uses `--spec-type none` and repeats the strict request pair three times. Check canonical message SHA-256, content SHA-256, request SHA-256, finish and usage against plain for each strict pair. This tests discrete output parity on these prompts. It does not measure every logit in ULPs.

For the initial persistent-server survey, cycle the same tier order without restarting between passes. MiniCPM5 warm medians were 209.0 / 210.1 / 210.6 tok/s, yet in pass one fast accepted 175/216 drafts and turbo 173/236. Both later passes accepted 185/185. These samples explain why a zero prompt-cache count alone is insufficient to isolate new edits. Qwen4 warm medians were 128.6 / 106.4 / 116.6 tok/s. Every Qwen4 warm row accepted 204/204 and all 18 responses matched in content. Timing varied despite identical acceptance. Qwen4 is a baseline control, with no new claim of monotonicity. Peak process HWM was 22,638,596 KiB.

Each live run used a systemd scope with MemorySwapMax=0. The persistent LLM survey used MemoryMax=27G and paired runs used 23G. The server monitor sampled VmHWM and VmSwap every 100 ms. Process RSS excludes some device allocations. The host can have unrelated swapped pages. The service stop used a temporary runtime override disabling SIGKILL and the stop timeout. Servers received SIGTERM and were waited on. The service was restarted after each scope.

## Oryon assembly experiment

Use a single core (CPU 7), K=N=2048, independent packed matrices filling up to 128 MiB per shape, 4 KiB end padding and the same hot activations. Generate finite scales and signed blocks following the [Wave 14 runner](../../crates/kernels-sys/tests/wave14/runner.rs) with xorshift32 seed 934575. Compare the release `oxe_vl_gemv` dispatch for M=1, 4, 8 and 16. For M=1 also call Wave 14 Q4_K, Q5_K and Q6_K directly, then the same leaves with this local assembly insertion after the first instruction at label 2 in each block loop.

```asm
    // record_bytes = 1152, 1408, 1680 respectively
    // hints = 5, 5, 7 respectively
    .set ahead, record_bytes
    .rept hints
        prfm pldl1keep, [x2, #ahead]
        .set ahead, ahead+256
    .endr
```

Compare every M=1 output byte against dispatch before timing. Rotate dispatch, direct and hinted order across three scans. Divide weight bytes by median scan time. This is effective weight throughput with the packed panel read once in the numerator, independent of lane count. It is neither a hardware DRAM counter nor an end-to-end decode rate.

| Packed format | M=1 dispatch | M=4 | M=8 | M=16 | M=1 direct | M=1 hinted |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K | 31.66 | 14.80 | 8.35 | 4.77 | 31.57 | 30.70 |
| Q5_K | 25.36 | 12.07 | 7.58 | 4.53 | 25.17 | 22.32 |
| Q6_K | 27.63 | 17.71 | 12.57 | 7.89 | 25.79 | 22.87 |
| Q8_0 | 64.66 | 41.57 | 24.31 | 11.48 | — | — |

Units are decimal GB/s. M=1 output bytes concatenated across Q4_K, Q5_K and Q6_K matched in all three implementations, SHA-256 `2002ead3a8b214ccdd37c21ff3f13098376104363546dea3d2cd36ee6163d17b`. Peak VmHWM was 136,632 KiB and swap was zero. The direct-to-hinted comparison isolates the hint change. Reject this schedule. IQ4_XS, full vocabulary head shapes, GDN and QSA were source-audited only, with no isolated cycle measurements.

## Ranked follow-ups and transfer tests

The device results above apply to Yoga only. These are experiments in descending order of expected value after the replay change.

| Priority and mechanism | X Elite Linux | M4 Pro macOS | M1 macOS | M2 Linux |
|---|---|---|---|---|
| 1. Protect edit history | DSpark cold/warm pairs with CPU verify and device prefill | Repeat on Metal with identical prompt boundaries | Repeat with DotProd and Metal separately | Repeat on CPU and Vulkan with separate KV |
| 2. Share K and V across queries | NEON FP32 two-query panel | Metal threadgroup tiles, then SME2 panel comparison | Metal tiles or same NEON | Rust SPIR-V workgroup tiles |
| 3. Verify more rows per weight read | SMMLA with paired lanes | Compare I8MM and resident Metal, use FMOPA for dense FP32 panels | Four independent SDOT chains, shared unpack | Feature-gated CPU pair or SPIR-V vector loads |
| 4. Keep recurrent state and sparse gathers local | Fuse GDN state access, coalesce QSA pages | Chain Metal dispatches on one resident bank | Same graph, smaller groups | Reuse arena offsets across dispatches |
| 5. Move compressed dense weights once | HMX W4A8 plus HVX expansion | Metal unpack in registers | Same, benchmark under smaller working sets | SPIR-V integer unpack |

For ANE on each Apple target, first demonstrate a supported submission path with measured round-trip time and memory. Only then test a fixed-shape dense panel against the resident GPU. No ANE execution is assumed on Linux or macOS. Keep mutable KV and irregular expert selects on the owning backend.

### Attention and the image budget

In `crates/image-dit/src/ideogram46.rs`, relaxed `online_rows` gathers 64 × 256 FP32 K and V elements each, 128 KiB total per worker, from 54 KiB-stride rows. With a nominal 192 KiB L1, duplicating this tile can crowd out Q and output. Compute two independent scores per K load in a register-blocked loop, then share each V load across both outputs. Preserve the 16-accumulator reduction tree, online maxima, per-query skip mask and key order. Check tail queries, cancellation and long-grid f64 folding. Compare exact FP32 first. BF16/FP16 changes rounding and needs separate quality testing.

Using the [earlier stage trace](V071-DENSE-W4A8.md), 53.97 − 25.32 HMX − 13.92 attention leaves 14.73 s. Even completely hiding attention leaves 40.05 s. Sub-35 requires over 5.05 s more savings, sub-25 exceeds the entire HMX budget alone, and 100× over 2,144 s requires 21.44 s. Try bounded double buffering of the next projection's DMA and CPU preparation during independent work. Attention needs completed QKV and the output projection needs attention. Time dependencies and drain costs before claiming overlap.

### Instruction audit

Static counts in the JSON come from GNU objdump on the release `oxe_shim.o` and `oxe_wave14_head_dense.o`. The Q4_K and Q6_K samples use `oxe_vl_*_run_wide_small`, and Q8_0 uses `oxe_vl_q80_run`, with 2, 4 and 8 lane pairs for M=4, 8 and 16. Counts cover whole symbols, including alternative branches. `sp_q` counts explicit Q-register LDR/STR/LDP/STP instructions based on SP. Stack tiles are intentional in some paths. A zero in a dispatch wrapper says nothing about its callees. These counts cannot establish a 20–50% compiler loss.

* M=1 already has eight-row Q4_K SDOT in `oxe_vl_q4k_decode_asm.inc`, Q6_K decode assembly and dedicated Q5_K and Q8_0 kernels. The Wave 14 dense leaves for Q4_K, Q5_K and Q6_K each show 128 SDOT instructions and no PRFM. Qwen4's `iq4xs_decode.S` issues four PRFM hints at +400 and codebook SDOT. Compare prefetched bytes per useful row with one fewer lookahead on expert misses. For M1 retain DotProd dispatch and pack two independent rows per activation load without I8MM or BF16.
* M=4/8/16 already share scale unpack across paired activations. Q4_K has 18/36/72 static SMMLA and 20 PRFM each. Q6_K has 32/64/128 and 14 PRFM each. Q8_0 at M=16 has 62 SP-based vector memory instructions versus 30 at M=8. Inspect the loop back edge and compare two 8-lane panels against one 16-lane panel, including repeated weight traffic through shared L2. Keep Q5_K minimum subtraction per sub-block, Q4_K per block, and Q6_K head reduction order. BFMMLA does not implement these integer dots.
* In `flash_fuse_gdn.inc`, pre/post fusion still leaves GDN.33 separate. Compare state bytes and barriers with the WY stages in `chain.metal` and `crates/metal/src/gdn.metal`. Keep the recurrence causal and test rollback. In `flash_fuse_attn.inc`, QSA selection remains separate. Batch page reads by physical locality and restore logical order before reduction. Reuse the arena in `crates/gpu/src/spirv_jit.rs`. SME2 already has FP32 FMOPA in `oxe_sme2_m4.S`. Charge packing and streaming-mode entry to the panel.

### Dense HMX applicability

The DSP source is in `npu/oxn/dsp/oxn_hmx_w8a8.c`. [PR 186 measurements](V071-DENSE-W4A8.md) combine compressed DMA, HVX expansion and fewer readouts. Group 128 moves 2,304 vs 4,352 bytes per record. The expanded VTCM footprint remains. At B=8 or 16 a 32-row tile is only 25% or 50% occupied before RPC overhead. Benchmark resident dense QKV and gate/up at M≥32 first, then measure the crossover including packing, activation quantization, barriers and output reads. Compare MiniCPM5 shared layers, Qwen4 dense projections and Nanbeige dense FFN independently. Keep grouped experts separate.

A new signed symmetric W4 quantization cannot reproduce GGUF K-quant scales and minima. It cannot enter strict prefill, including on relaxed requests. A lossless candidate instead fuses the existing format's QKV stores or SwiGLU with the next activation pack, preserving intermediate rounding and checking full outputs. Norm needs the complete row. Keep T0 scalar while workers own HVX, reserve one command slot, and include scratch and DMA in the memory budget. Require same-backend plain replay, taint isolation and backend-specific cache keys. For Metal also compare finite full logits and KL with FP32 and llama.cpp Metal before changing defaults.
