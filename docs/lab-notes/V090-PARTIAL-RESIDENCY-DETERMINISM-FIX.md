# Qwen4 partial residency on Yoga

**10/10 at 254 slots and 10/10 at 128 matched the 256-slot reference.** Each launch used a fresh process and cache directory. The [run records](V090-PARTIAL-RESIDENCY-DETERMINISM-FIX.json) include the reference hashes, admitted quotas, hot slots and unit peaks.

## What went wrong

The [original gate](https://github.com/oxstack/oxe/blob/0faaadebafd97921364f283ba202b096083846be/crates/server/src/tests_qwen4_strict_gate.rs) went straight from guarded prefill to unguarded `GraphCtx` verification. The background worker can still be filling Main. It selects a free slot and touches pages **before** publishing ownership. A concurrent verification miss can select the same slot. Both writers can then publish different mappings and submit reads to one destination. Router stamps cannot protect an unpublished allocation. Full pools had already parked the worker in the resident control.

The archived 254-slot outlier began at width 2. Five fresh runs of the original binary at 254 matched the reference. On the original binary I also observed a 245-slot failure at width 25, row 18, token 0 (dense 5.158071, replay 5.0905867). The earlier widths matched and the speculative read counter was zero. The same 245-slot quota passed after the fix. No slot trace survived the historical 254 run, so attribution of that specific hash to the race remains inferential.

Graph verification now pauses the registered worker through the entire call. Nested guards release it only after the last caller returns. The parked worker needs no extra lock. Separately, early FETCH now defers an oversized union to BATCH for bounded wave pinning. That case cannot explain 254 slots because 25 top-eight rows contain at most 200 distinct experts. Q4_K_S uses the uniform plan. Lookahead limits, kernel selection and reduction order are unchanged.

## Method

Source `7be8cfd8` on Snapdragon X Elite X1E-80-100, Linux aarch64, Qwen4-35B-A3B-UD-Q4_K_S with read-only R4 sidecar, v73 device prefill, native MTP depth 3, 12 threads. Run the ignored server library test `native_mtp_full_row_replay` with features `flash,flash-npu-device`, prewarm enabled and `MemorySwapMax=0`. Set `OXE_QWEN4_EXPERT_LIMIT_MIB` to 18374 or 9271 for this model and verify the actual quota. Two attempts at the full control admitted 250 and were excluded from the reference.

Prefill the 4,096-token prompt twice with a reset. Verify widths 2, 4, 8 and 25, commit all but one lane and restore the checkpoint for argmax replay. Compare every finite FP32 bit and filtered distribution, including discarded lanes. Hash each little-endian row and then the concatenated hex digests. All 20 target launches matched the resident checkpoint and all 39 row fingerprints, covering 248,320 logits per row. Width 25 produced `d37941d0f4b95b6547d90b82f33863c5b079605977b7f0a9eab11ca864e3165e`. This checks the specified prompt and schedule.

## Resident decode

Both servers had 256/256 experts, ten hot slots, context 17,408, ubatch 2,048 and strict MTP depth 3. Repeat medians in tok/s use passes 2–4 of the [shared-session replay](https://github.com/oxstack/oxe/blob/0faaadebafd97921364f283ba202b096083846be/tools/lab/snapdragon/mtp_replay.py), 96 outputs per case. Only CI files changed between baseline `e71461ed` and branch base `8911306f`.

| Build | Prose | Code | Edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|
| Baseline | 46.3 | 90.2 | 98.2 | 123.5 | 36.6 |
| Fix | 112.6 | 93.7 | 128.4 | 117.8 | 42.7 |

The fix used 21.99 GiB peak RSS, 0 B swap and 0.00% idle CPU over ten seconds. All 24 greedy cases matched the archived plain token hashes. Both builds differed from plain on all four sampled cases. This branch does not include #254's fixed-seed replay change. Sampled hashes here do not test distribution quality.

Warm edit was lower in the mixed suite. A separate test primed the 828-token edit once, then repeated it 20 times with full prompt reuse and 96 outputs. Median decode was 121.2 tok/s on baseline and 134.3 on the fix. All 40 token hashes matched plain. The wide ranges in both runs preclude a zero-regression guarantee.
