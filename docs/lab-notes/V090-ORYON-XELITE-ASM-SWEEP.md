# Snapdragon X Elite Repack8x8 qualification

**Keep the current kernels.** Paired Q4_K activation loads at T=3–4 saved about 2% of cycles in isolation. The Q4_K-only candidate lost five of six live medians on Qwen4-35B-A3B-UD-Q4_K_S. It passed every numerical check. No new assembly qualified for production.

## Live results

A is main at `1195a6ee`. B changes only the two-pair Q4_K load sequence. Each cell is the median of three fresh processes in A B / B A / A B order. The first row measures whole-prompt prefill. The rest measure decode. All rates are tokens per second.

| Workload | A | B | Change |
|---|---:|---:|---:|
| 4,096-token prefill | 360.55 | 352.65 | −2.19% |
| Prose | 39.64 | 33.65 | −15.11% |
| Code | 51.97 | 45.53 | −12.39% |
| Edit | 58.29 | 58.09 | −0.35% |
| Warm edit | 114.97 | 46.61 | −59.46% |
| Sampled prose, T=0.6 | 41.91 | 42.44 | +1.25% |

Warm edit varied most. A accepted 76/76, 88/88 and 88/88 draft tokens. B accepted 48/48, 91/92 and 76/76. Both builds had two launches with ten hot RPC slots per layer and one with nine. Host timing and draft scheduling varied even at full residency. These observations limit how much of the throughput difference can be attributed to the load sequence. The sampled improvement alone does not establish a repeatable win.

All six processes prewarmed 40/40 layers with 256/256 experts, device NPU prefill, strict native MTP depth 3 and SAM enabled. The model directory including the R4 sidecar was mounted read-only. Each process had a private cache, one sequence, context 6,144, ubatch 2,048 and idle reprefill disabled. Each ran one shared-session pass of [mtp_replay.py](../../tools/lab/snapdragon/mtp_replay.py) with the 16K case omitted. The seven-token prime and 4K cases generated eight tokens each. Prose, code, edit, warm edit and sampled prose generated 96 each. Only warm edit reused KV, all 828 prompt tokens. Sampling used seed 42, top-k 32 and top-p 0.9.

* **Parity** against a separate plain A process with speculation disabled was 18/18 greedy and 3/3 sampled for each build, including the prime. Token-ID and UTF-8 hashes matched. Fixed-seed replay checks these particular completions.
* **Logits** matched across builds at widths 2, 4, 8 and 25. The device test `native_mtp_full_row_replay` compared all 248,320 finite scores per row bitwise against replay after compact restore, including filtered sampling distribution checks. SHA-256 digests of the 39 rows agreed across builds, covering 9,684,480 values. The test uses two 4,096-token prefills at context 4,608. Three partial baseline attempts at 244, 240 and 247 experts per layer were excluded before both builds ran at 256.
* **Memory and idle** were measured per process. All live units ran with `MemorySwapMax=0`, zero cgroup swap peak and 0 B VmSwap. Maximum VmHWM was 21.695 GiB for A and 21.703 GiB for B. CPU time came from process ticks over ten seconds after three seconds of rest. A read 0.10%, 0.00%, 0.00%. B read 0.00%, 0.10%, 0.10%. Each 0.10% represents one tick. B missed the 0.00% idle target. All server logs confirmed FastRPC release after graceful stop.

## What the panels measure

Linux AArch64, 12-core Snapdragon X Elite X1E-80-100, 32 GiB, GCC 16.1.1 and Rust 1.100.1. A is [1195a6ee](https://github.com/oxstack/oxe/commit/1195a6ee62301313465ee3efe92a8c4702a3b97c). Both device servers use the workspace release profile with fat LTO and the same `flash-npu-device` feature. The [receipt](V090-ORYON-XELITE-ASM-SWEEP.json) records the binaries, per-run results and hashes.

Each of three single-thread runs on CPU 9 alternated main and candidate order over 15 measured trials after warmup. Each trial made eight calls. The JSON pairs the median user cycles from `perf_event_open` with median useful decimal GB/s from monotonic raw time. Each unit counts one packed weight block once across all lanes. K formats have 256 weights per block, Q8_0 has 32. The panels are reused, so these rates cannot estimate DRAM bandwidth.

At every width 1–8, the harness compared all output bytes before timing the last randomized fixture. The ten comparisons per case include eight randomized fixtures and two calls using model data. The same deterministic fixtures repeat across runs. Paired gate/up calls compare final scratch buffers and both quantized halves. Odd lane counts retain the existing tail behavior.

* The 2,048 × 512 down panels use Q5_K from layer 0 and reshaped Q4_K and Q6_K blocks. Paired gate/up uses two 512 × 2,048 panels. Q4_K comes from layer 10 gate and up. Q6_K uses output weights, also tested directly as a 512 × 2,048 head slice. This model has no Q6_K experts.
* Neither shard contains Q3_K. Its weights are synthetic throughout. The first two calls for every format use activation inputs derived from the layer 0 Q8_0 attention injection tensor. The harness dequantizes and requantizes these tensor values to supply activation inputs.
* Q8_0 uses 8,192 blocks per call from layer 0 QKV gate, layer 3 attention output, layer 0 shared down and layer 0 SSM output, at K of 2,048, 4,096, 512 and 4,096 respectively. The two 4,096-wide panels exercise the same shape with different excerpts. The verify-lane API does not establish coverage of every specialized dense dispatcher.

## Instruction coverage

The broad experiment changes four-vector activation LD1 to two LDPs and an ADD in Q4_K and Q6_K, switches Q3_K and Q5_K from L1 stream to L2 keep and increases Q8_0 lookahead from four to eight 136-byte panels. Q3_K and Q5_K already use paired loads. Q4_K T=7–8 already has the change from #255. Q6_K singleton uses SDOT, and the fused Q6_K gate/up tile already pairs its loads. Unchanged paths serve as controls.

In the release shim, the first SMMLA loop backedges in Q8_0 specializations for one through four lane pairs contain 6/8/6/8 vector LDPs, 8/16/24/32 SMMLAs, two PRFMs each and zero LD1 or SP-relative accesses. Staging and stores outside the loop still use the stack. T=1 at these shapes goes through the existing Wave 4 decode leaf.

| Q4_K release object | T | A cycles | B cycles | A GB/s | B GB/s |
|---|---:|---:|---:|---:|---:|
| Down | 3 | 33.02 | 32.32 | 14.85 | 15.18 |
| Down | 4 | 34.32 | 33.63 | 14.31 | 14.60 |
| Gate and up | 3 | 30.13 | 29.39 | 16.29 | 16.63 |
| Gate and up | 4 | 30.36 | 29.72 | 16.09 | 16.47 |

The table takes the median of the three trial medians. Each release run saved 1.81–2.49% in these four cases. B extends the existing Q4_K narrow assembly condition from four pairs to two or four. This advances the activation pointer by 64 bytes after two paired vector loads in the same SMMLA order.

The other changes stayed in the lab.

* Q4_K T=5–6 saved only 0.14–0.55% across the clean sweep, within the variation seen on untouched controls. Q3_K had no consistent material gain. Q5_K T=1 initially looked promising during compilation. The quiet sweep showed a small regression and a release build combining it with Q4_K saved 0.92%, −0.04% and −0.05% on Q5_K. B omits it.
* Q6_K T=2 saved 0.08–0.97% on the output slice but lost cycles in two of three down runs. T=4 lost cycles in both shapes. Q8_0 T=2 saved 0.66–1.37% on QKV and 0.58–0.65% on shared down but lost cycles on both 4,096-wide projections. No common replacement won cleanly.

## Reproduction

Use a private `CARGO_TARGET_DIR` and the first read-only shard. Copy the baseline release kernel archives into `$CARGO_TARGET_DIR/base-archive` before building B. From the repository root, run `python3 -I tools/night-oryon/inputs.py "$SHARD"`, then `bash tools/night-oryon/panels.sh elite` on the baseline sources for the broad sweep. For the release comparison, build B with `.if %c[np] == 4 || %c[np] == 2` in the narrow Q4_K pair macro, then run `bash tools/night-oryon/panels.sh` without an argument. For each build repeat the following command three times and retain each CSV separately.

```sh
systemd-run --user --scope --quiet -p MemorySwapMax=0 taskset -c 9 \
    "$CARGO_TARGET_DIR/panels" "$CARGO_TARGET_DIR"
```
