# H7C · Snapdragon X Elite partial-residency parity and resident tree qualification

**#279 passed the 192-slot rerun. Keep resident trees opt-in.** On Yoga, all three default speculative passes at the 16 GiB limit matched both plain controls on all six requests. The resident candidate improved Q3 Cold Edit by 10.08%, but UD Cold Edit, Q3 Warm Edit and Q3 Sampled crossed the −2% regression limit.

## Token and resource checks

| Configuration | Greedy matches | Seeded matches | Peak VmHWM |
|---|---:|---:|---:|
| Q3_K_XXS · 192 minimum · main | 15/15 | 3/3 | 12.21 GiB |
| UD-Q4_K_S · 256/256 · each arm | 30/30 | 5/5 | 21.24 GiB |
| Q3_K_XXS · 256/256 · each arm | 25/25 | 5/5 | 14.24 GiB |

All 27 servers recorded **0 B peak cgroup swap and 0.00% idle CPU**. Peaks in the table include the plain controls. The 192-slot comparison counts each speculative output once after checking it against both controls. Code, Warm Edit and Sampled reproduced the plain digests throughout. This establishes exact token parity for these requests and seeds. A finite replay cannot rule out every possible scheduling race.

On UD at 256/256, `native_mtp_full_row_replay` repeated device prefill, restored checkpoints and compared dense verification with argmax replay at widths 2, 4, 8 and 25. All **39/39 rows matched at 0 ULP** across all 248,320 logits per row, including discarded lanes. This checks the verifier. The request comparisons separately check the tokens produced through speculation. Three earlier replay launches admitted 240, 241 and 249 slots and were excluded from the full-residency gate. The qualifying replay recorded 0 B peak cgroup swap.

## Five-run medians in tok/s

| Workload | UD A | UD B | Change | Q3 A | Q3 B | Change |
|---|---:|---:|---:|---:|---:|---:|
| 4K prefill | 195.291 | 198.529 | +1.66% | 146.094 | 145.346 | −0.51% |
| Prose | 29.325 | 36.160 | +23.31% | 20.690 | 23.607 | +14.10% |
| Code | 30.420 | 41.306 | +35.79% | 24.276 | 25.763 | +6.13% |
| Cold Edit | 40.480 | 37.464 | **−7.45%** | 40.173 | 44.221 | +10.08% |
| Warm Edit | 37.712 | 48.470 | +28.53% | 32.867 | 29.577 | **−10.01%** |
| Sampled | 21.573 | 23.355 | +8.26% | 18.219 | 17.086 | **−6.22%** |

### What the cap changed

[H7B](V090-HYPERION-XELITE-TREE-PROMOTION.md) priced rows beyond six and deferred to selected copies of at least two tokens. That left six rows available even when verification was expensive and no long copy won. Q3 Cold Edit used trees on 36 of 51 steps. The [mixed expert formats](V090-XELITE-Q3K-XXS-REBENCH.md) and step timings alone cannot isolate the cost of Q3_K dequantization.

B measures greedy verification time divided by actual planned rows for widths of six or more. It gives the latest observation half the weight after initialization. At 16 ms/row or higher it limits the remaining calibrated plans to five rows including the anchor, drafts at most four levels and yields to even a one-token winning copy. Narrow plans do not update the wide estimate, so a slow observation can hold the cap until calibration resets. This average includes fixed costs and is distinct from the existing prediction of marginal cost. There is no model lookup.

* **Q3 Cold Edit** used trees on 37 of 77 steps, 32 at width five. Steps fell from 114 to 77 despite pooled verification rising from 103.94 to 142.35 ms/step. On Warm Edit, steps fell from 159 to 102 while verification rose from 84.0 to 144.7 ms/step. Sampled used zero calibrated plans across 321 candidate steps.
* **UD Cold Edit** used trees on 97 of 133 steps, 55 at width five. A took 189 steps. Pooled verification rose from 61.65 to 83.71 ms/step. B ranged from 30.46 to 53.49 tok/s. Even after settling, UD Prose A ranged from 27.84 to 43.45 tok/s. The last UD B launch ended at 95.6 °C on the hottest CPU sensor. All timed launches count. The readings do not establish a thermal cause.

## Reproduction and scope

[Run receipt](V090-HYPERION-XELITE-H7C-VERIFY-PROMOTE.json) includes token hashes, executable hashes, rates, width histograms, tree counts, pooled step costs and resource readings. Yoga has 32 GiB and a Snapdragon X Elite X1E-80-100 running Linux AArch64. The 16 GiB limit applies to the service. The server used a locked release build with `flash,flash-npu-device`, read-only model directories, a fresh private cache per launch, one sequence, prewarm enabled, idle reprefill disabled, 12 decode and batch threads, context 5,120, ubatch 2,048, reasoning off and no external draft model.

The [#278 protocol](V090-HYPERION-XELITE-SPEC-TREE-QUAL.md) starts with 4,096 input IDs (42 through 297 repeated 16 times) and one output token. Each subsequent request generates 96 tokens with EOS ignored. Only Warm Edit reuses KV (46 tokens). Sampled uses temperature 0.6, seed 42, top-k 16, top-p 1 and min-p 0. All other requests are greedy. UD repeats Sampled greedily as an additional correctness check. The harness checks strict mode, length and cache counts and compares SHA-256 over token ID arrays serialized with Python `json.dumps` defaults.

* **s** uses [main after #279](https://github.com/oxstack/oxe/commit/adf991cc5bc3d12ec1784b67fc50c339b2d22710), CPU prefill and the GSQ-RCO Q3_K_XXS weights with IQ4_NL PLE. An 8,610 MiB expert ceiling under MemoryMax=16G admitted 192 minimum slots per layer and 86% overall. P disables speculation at startup with `--spec-type none`. R keeps native MTP loaded and sends `speculative=false`. Three fresh A servers used default native MTP with the tree variable unset.
* **u** and **q** use the same H7C release executable for both arms under MemoryMax=27G. UD-Q4_K_S uses stock strict device prefill with 336 dense linears, two malloc arenas and a 128 KiB trim threshold. Q3 uses CPU prefill. Both plain references ran first (R for UD, P for Q3). Each timed series followed a 45-second settle and used A B B A A B B A A B. A uses depth three and `OXE_MTP_TREE=0`. B uses `OXE_MTP_TREE=10 --spec-draft-n-max 5`. Both enable tree tracing. The 4K column measures whole-prompt prefill, before speculative decode. Other rates measure decode. Timing changes on 4K and the narrow sampled path can reflect run variability.

All servers used MemorySwapMax=0. Idle CPU measures process user and system ticks for three seconds after one second of settling. VmHWM covers process pages and excludes some device memory. The receipt records the hottest CPU thermal zone after each server exits. These are isolated service measurements. Host swap was in use.

The resident measurements used `72fc18c8` before rebasing onto the merged #281. The rebase onto `a1c48139` retained byte-identical engine and planner sources in [e71b00e2](https://github.com/oxstack/oxe/commit/e71b00e262fe5d0d61599d7768b440a781ad60fd). The JSON records the measured executable hashes. The per-run `phase_ms` pair gives mean draft and verification time per step including host work through path selection. Width histograms include copies. `planned_widths` counts only calibrated plans. The extra UD Greedy row is a parity control.
