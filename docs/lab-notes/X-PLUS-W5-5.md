# W5-5 on Snapdragon X Plus

Local Linux AArch64 engineering run on an eight-core Snapdragon X Plus with 32 GiB shared RAM, Oryon, Adreno X1-45 and Hexagon v73. Each ABBA column represents one process. The last two columns average each pair of trials. A uses the kernels at `912940c3` with the same measurement loops as B, except in the explicitly labeled Hexagon experiment. Shared host activity varied during the runs. Interpret the timings as local engineering data.

## Adreno FQ6 greedy head

Milliseconds from submission through greedy readback for K=2048 and N=248320 with synthetic packed weights and resident panels. Each process took the median of seven timed calls per M after a warm-up. The reported subgroup width was 128.

| M | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8.020 | 7.898 | 7.654 | 8.056 | 8.038 | 7.776 |
| 4 | 15.616 | 15.863 | 15.931 | 15.860 | 15.738 | 15.897 |
| 8 | 15.524 | 15.569 | 15.642 | 15.645 | 15.585 | 15.605 |
| 10 | 21.825 | 21.750 | 22.053 | 21.703 | 21.764 | 21.901 |
| 12 | 22.295 | 22.294 | 22.433 | 22.168 | 22.231 | 22.363 |
| 13 | 27.521 | 22.368 | 22.314 | 27.352 | 27.437 | 22.341 |
| 14 | 27.842 | 24.543 | 24.639 | 27.757 | 27.800 | 24.591 |
| 15 | 27.903 | 25.578 | 25.761 | 28.095 | 27.999 | 25.670 |
| 16 | 28.282 | 27.216 | 27.590 | 28.254 | 28.268 | 27.403 |

A rounded every M in 13–16 up to 16. B specializes the scaled FQ6 output head for each of those widths and walks the packed panel once. M up to 12 is a control. Other geometries, raw projections and larger batches retain their original shaders. Both trials at every changed width beat both controls. An earlier ABBA also measured 28.187 to 27.118 ms at M=16. The 20 ms target remains open.

In a separate screen, two projection dispatches in the same per-panel command buffer before inverse rotation took 31.252 ms for 8+8 and 37.521 ms for 12+4 at M=16. A single dispatch with two eight-row groups took 29.644 ms. All three reread the weights. These variants were dropped. A separate subgroup shuffle experiment returned a Vulkan device-lost error and was discarded. All seven device tests passed on the selected shaders. Timings alone cannot establish that the original shader spilled registers.

The live tests check every scaled FP32 bit against a scalar projection over repeating synthetic columns and check full and partial greedy winners against the CPU inverse. They also cover fence draining on a failed callback and rejection of invalid activations before MTP advances.

## FQSV2562+ greedy proposals

Milliseconds per shortlist using six pinned workers, rank 256 and eight exact directions. Each process ran 64 deterministic queries and timed five more passes over them for each rerank size. The table reports medians from a confirmation ABBA. B measured the fused implementation before it was moved behind the optional Cargo feature `fitq-fused-shortlist`. The feature build reproduced both digests and matched a single-worker rerun. All four runs matched the digest over every proposed ID and FP32 margin bit for both sizes, with zero scalar fallbacks.

| Blocks | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 0.8548 | 0.9486 | 0.9414 | 0.9414 | 0.8981 | 0.9450 |
| 32 | 1.0816 | 1.1881 | 1.1684 | 1.1286 | 1.1051 | 1.1783 |

The initial ABBA favored fusion at both 16 blocks (0.904 to 0.804 ms) and 32 blocks (1.062 to 1.031 ms). The repeat above reversed both results. The existing path remains the default and the 0.55 ms target remains open.

The fused path makes one persistent pool call. Three internal team barriers publish the quantized query, 128 leading rotations and final rerank IDs before a single join. It retains one FP32 expansion of the rounded A8 input to preserve the original reduction order. Four NEON basis projections share query loads. The draft pass expands truncated BF16 in four lanes and uses separate FP32 multiplies and adds. Cached integer dots save the second prefix read for about 0.95 MiB of additional scratch. The certificate and exact packed rerank retain their original arithmetic.

## Qwen4-35B FITQ2 at 3 BPW

Each process used six workers, a preverified model, Adreno and 32 generated tokens. Rates cover 31 decode steps after the first prediction. The initial runs used a 6144 MiB streamed expert hot set because resident admission failed. Each table uses the second pass after resetting the engine in each process. Plain greedy used the 16-token counting seed. Split greedy used the 29-token replicated database prompt, K=8 MTP and the 16-block sidecar. This first comparison includes the optional fused shortlist in B. Other workloads limited available memory and contributed timing noise.

| Plain | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 2.6597 | 2.9618 | 2.3093 | 4.0173 | 3.3385 | 2.6356 |
| Minor faults | 246 | 243 | 243 | 243 | 244.5 | 243 |

| Split with experimental shortlist | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 2.3196 | 2.9715 | 2.6278 | 2.2865 | 2.3030 | 2.7996 |
| Verify head ms | 18.3149 | 14.9825 | 15.9449 | 18.9070 | 18.6110 | 15.4637 |
| Draft ms per proposal | 0.9305 | 0.9924 | 1.0091 | 1.5728 | 1.2516 | 1.0008 |
| Minor faults | 68 | 1235 | 3686 | 27192 | 13630 | 2460.5 |

The following comparison isolates the split change with the existing shortlist in both builds. It uses the same streamed setup after the test suite finished.

| Split with default shortlist | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 2.5522 | 3.0032 | 2.9109 | 2.8591 | 2.7057 | 2.9570 |
| Verify head ms | 18.5533 | 14.5566 | 15.0935 | 18.8187 | 18.6860 | 14.8251 |
| Draft ms per proposal | 1.0196 | 0.8568 | 0.8928 | 1.0125 | 1.0160 | 0.8748 |
| Minor faults | 78 | 9 | 8 | 1556 | 817 | 8.5 |

The final split build cut mean head time by 3.86 ms (20.7%) and improved warm decode by 9.3% in this streamed run. Both B head times were lower and both B decode rates were higher than either control. The differing fault counts and host load limit attribution of the full speed difference to the head.

A second plain ABBA used resident weights with the final default build after memory became available. A2 needed admission retries before it could start. Warm passes had zero minor faults.

| Resident plain | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| Decode tok/s | 11.2755 | 10.9599 | 10.9097 | 9.7369 | 10.5062 | 10.9348 |
| Minor faults | 0 | 0 | 0 | 0 | 0 | 0 |

The plain single-row kernel is unchanged. The resident and streamed means moved in opposite directions. The spread between controls precludes a plain decode speed claim. Each plain replay matched 31/31 BLAKE3 hashes over full FP32 vocabulary rows on both passes, including against a separate resident baseline. Split greedy matched all 32 emitted IDs against a separate plain replay of the same prose prompt, with 18/94 accepted in each pass. Both workloads reported zero scalar fallbacks. The split comparison checks generated IDs, since device-side greedy reduction returns winners without materializing every logit.

The split head prepares A8 once, submits the Adreno vocabulary prefix, primes MTP, computes the CPU suffix and then joins. MTP and the suffix share the pinned team and run in order while the GPU can make progress. The verify head timing includes both host jobs and the fence wait. The device path can overlap ordered Hexagon mix projection with Oryon injection during MTP when hybrid execution is active.

## Hexagon v73 width experiment

This separate diagnostic holds the code constant and varies the mix, router and executor guards together. A caps hybrid execution at eight rows. B permits up to sixteen. A local fixture paired the staged exact BF16 panels with the streamed expert loader and the full BF16 memory admission check. This combination is outside the normal example CLI. It used a 6144 MiB hot set, six workers, Adreno, a 17-token counting prefill and K=8. Each process ran M=9 through 16 in order with the corresponding prompt prefix as the verification input.

Full verification throughput in tok/s includes checkpoint, forward, full logits, restore and hashing in `profile_verify`. It excludes load and prefill. Other build and test activity on the host makes the absolute rates noisy. Both wider trials lost to both controls at every width.

| M | A1 | B1 | B2 | A2 | A mean | B mean |
|---|---:|---:|---:|---:|---:|---:|
| 9 | 9.994 | 2.305 | 1.990 | 2.977 | 6.485 | 2.147 |
| 10 | 8.784 | 2.224 | 2.101 | 4.812 | 6.798 | 2.162 |
| 11 | 7.408 | 2.439 | 2.565 | 4.796 | 6.102 | 2.502 |
| 12 | 7.691 | 2.741 | 2.622 | 5.340 | 6.516 | 2.681 |
| 13 | 8.272 | 2.773 | 2.892 | 6.133 | 7.203 | 2.833 |
| 14 | 13.187 | 2.853 | 3.161 | 5.609 | 9.398 | 3.007 |
| 15 | 12.171 | 3.325 | 3.236 | 7.531 | 9.851 | 3.281 |
| 16 | 9.220 | 3.636 | 3.381 | 7.111 | 8.165 | 3.508 |

The eight BLAKE3 hashes over the full FP32 logit matrices matched across all four processes, covering 100 rows in each run. The cap stays at eight. A separate three-device split-greedy smoke run generated the same 17 IDs as the start of plain decode, accepted 13 of 19 proposals, and recorded zero scalar fallbacks. It ran at 1.250 tok/s. The smoke run establishes correct execution with all three devices enabled. Their simultaneous utilization was not measured.

## Reproduction

Use the release profile for device tests. The default GPU package has the live tests gated off. Run both the full-width projection and inverse checks and the engine's split and fence tests.

```sh
cargo test --release --locked -p oxe-gpu --features hyperdrive --test fitq2_adreno -- --ignored --nocapture --test-threads=1
cargo test --release --locked -p qwen4exp --features fitq-adreno,npu-device --lib -- --ignored --nocapture --test-threads=1 native_rotated_head_parity
```

For the shortlist, build the same Qwen4 library test executable with `--no-run`, once with and once without the additional feature `fitq-fused-shortlist` and run it with `--ignored --nocapture --test-threads=1 live_shortlist` from a fixture directory containing the preverified model at `model/` and its sidecar at `plus.bin`. The rank-256, exact-eight sidecar came from `fitq-head-plus.py` without calibration prompts. Use identical inputs and the same timing harness on both revisions.

Run `fitq-qwen4` with six threads, 32 generated tokens, Adreno, `--streamed-hot-mib 6144` and warm-up enabled. Plain greedy uses `--hash-rows on`. Omit the streamed option for resident plain. The prose run adds `--mtp on --draft-head plus.bin --draft-k 8 --draft-blocks 16 --verify-split on` and the prompt from [the earlier run](X-PLUS-W2-S2.md). Only use `--preverified on` after checking the model shards against the manifest.
