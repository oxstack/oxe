# Round 10 on Apple M4 Pro: HTTP baseline (no records claimed)

Apple M4 Pro, 48 GiB, macOS arm64, Metal. Base `origin/main` 0c06c265. Raw rows:
[`V011-APPLE-M4-PRO-FINAL.json`](V011-APPLE-M4-PRO-FINAL.json).

## Outcome

**No optimization was shipped and no all-time high-watermark claim is made.**
This round produced the first loopback-HTTP measurement of all three models
on this machine at this commit. Each arm is a **single cold pass**: no ABBA
mirroring, no medians, so differences under about 5% are not evidence.
Not done: Qwen4 16K prefill, native MTP-3 vs MTP-5 split, Metal allocation
accounting, per-arm parity hashes against plain, Klein 1024², and the
gates other than the tree scan. Real FLUX.2 Klein weights are not staged on
this machine, and the synthetic trajectory gate was not run.

Protocol: release `oxe-server` (Qwen4 with `--features flash`), loopback,
`OXE_METAL=on OXE_BATCH_MAX_SEQS=1 OXE_FORBID_FALLBACK=1`, greedy,
129 generated tokens, `--no-idle-reprefill --reasoning off`. Qwen4 used
`OXE_METAL_STEP_TILES=1`, ctx 21,504; MiniCPM5 DSpark depth 7, f16 KV, ctx
8,192; Nanbeige DFlash2, ctx 8,192. Prose, code, cold edit and warm edit
prompts are the ones in `tools/lab/triple_prod.py` (code uses a short
`fibonacci` stub); 4K prefill is the first 4,096 tokens of a Rust source.
The archived high-watermark protocols may differ in prompts, so rows are
indicative only. The rate is the server-reported `predicted_per_second` or
`prompt_per_second`. The harness was not committed.

## Single-pass results (tok/s) vs high-watermark (HW)

| Model / arm | 4K prefill (HW) | Prose (HW) | Code (HW) | Cold edit (HW) | Warm edit (HW) |
|---|---|---|---|---|---|
| Qwen4 native strict | 701.5 (712.29) | 79.7 (76.91) | 86.2 (82.19) | 90.4 (155.10) | 132.0 (175.00) |
| Qwen4 native fast | 704.6 | 75.1 (73.80) | 88.8 (101.80) | 88.4 (150.70) | 130.8 (162.70) |
| Qwen4 native turbo | 703.4 | 87.7 (67.75) | 65.7 (99.00) | 88.2 (163.00) | 130.9 (167.70) |
| Qwen4 DFlash2 strict | 717.1 | 54.6 | 68.7 | 67.9 | 135.1 |
| Qwen4 DFlash2 fast | 724.7 | 58.8 | 79.0 | 68.3 | 137.7 |
| Qwen4 DFlash2 turbo | 760.9 | 60.2 | 70.9 | 67.2 | 136.0 |
| MiniCPM5 strict | 981.1 (984.42) | 81.1 (119.30) | 83.0 (121.10) | 65.9 (152.00) | 138.5 (232.91) |
| MiniCPM5 fast | 988.3 | 80.9 (141.00) | 68.4 (123.30) | 68.2 (162.70) | 140.6 (203.79) |
| MiniCPM5 turbo | 984.4 | 80.6 (142.40) | 69.7 (124.10) | 67.0 (173.20) | 138.7 (170.20) |
| Nanbeige strict | 361.5 (323.33) | 29.0 (42.80) | 34.0 (41.50) | 34.5 (59.34) | 25.4 (93.90) |
| Nanbeige fast | 358.5 | 22.0 (30.70) | 37.9 (29.90) | 45.2 (53.80) | 44.2 (100.20) |
| Nanbeige turbo | 356.3 | 29.5 (28.80) | 31.1 (31.10) | 21.3 (51.00) | 17.8 (99.10) |

Qwen4 "native" is the engine default; the MTP-3 and MTP-5 depths were not
separated. Parity, output agreement and MiniCPM5's 10/10 turbo acceptance
were not checked in this round.

## What the data says

- Single-pass cells above their high-watermark: Qwen4 native strict prose
  and code, Qwen4 native turbo prose, Nanbeige 4K prefill (all three modes
  above 340), Nanbeige fast code (37.9 vs 29.9), Nanbeige turbo prose
  (29.5 vs 28.8), and Qwen4 DFlash2 turbo 4K prefill (760.9, one pass). None is proven.
- Large gaps remain on edit workloads. Warm edit on Nanbeige varies from
  17.8 to 44.2 tok/s across modes with the same code path, which matches the
  Round 9 finding that Nanbeige run-to-run variance is not explained by mode
  policy.
- MiniCPM5 modes are not monotonic here (code 83.0, 68.4, 69.7); that
  needs mirrored passes before any conclusion.
- The harness's prompts differ from the archived ones, so the larger gaps
  (MiniCPM5 and Nanbeige edit workloads) may partly be protocol differences.

## Next steps

Mirrored ABBA passes per model with the archived prompts, a Metal command
buffer and host-sync profile on MiniCPM5 short requests, and the Klein
gate. None of these was started.
