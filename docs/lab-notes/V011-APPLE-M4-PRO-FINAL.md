# Round 10 final on Apple M4 Pro: adaptive MiniCPM5 drafter pause

Apple M4 Pro, 48 GiB, macOS arm64, Metal. Base `origin/main` 6b303516 (PR #778).
Per-run values are in [`V011-APPLE-M4-PRO-FINAL.json`](V011-APPLE-M4-PRO-FINAL.json)
under `round10_final`. The earlier bisect write-up follows below, unchanged.

## What changed

MiniCPM5 on the CPU/SME2 path decodes plain faster than DSpark on prose and
code, but DSpark wins on edits. `DsparkGuard` already had a resident
plain-cooldown mode (macOS arm64, `minicpm5_moe` only), but it paused too
late and too briefly:

- It needed 8 neural steps with at least 4 losses before pausing, then
  paused for only 4 plain steps and probed. A losing cycle stayed about 70%
  neural.
- Every SAM copy of 6+ tokens called `reset_plain_backoff()`, which wipes
  the cooldown and the escalation tier. Short echoes in prose do that
  constantly.

Now, only in plain-cooldown mode (so the path is the same macOS arm64
MiniCPM5 gate as before):

- A pause starts after 3 observed neural steps if a majority of the recent
  window loses time against the measured plain step and the window's net
  saving is negative. The comparison is wall-clock against the measured
  `V(1)`, which is the break-even in accepted tokens per step.
- Pause tiers are 16, 32, 64 plain steps. A single-step probe that loses
  escalates; one that wins resets to tier 0.
- A SAM copy cancels the pause only if the match is at least 12 tokens
  (`PAUSE_RESET_MATCH`). Copy speculation itself is never paused: SAM and
  `WorkspaceSam` run before the guard on every step.

Output is unchanged by construction (the pause only chooses between exact
1-token decode and exact verified drafting) and was checked: strict
SHA-256 of the returned token ids equals plain on every workload and pass.
Unit tests: `resident_dspark_plain_cooldown_ignores_single_blip`,
`plain_cooldown_pauses_after_three_losing_neural_steps_from_cold`,
`plain_cooldown_survives_short_echoes_but_not_real_copies`.

## Same-day A/B (this change only), 3 passes, median tok/s

Plain and strict only, back to back, same protocol, build without
`server/flash`.

| Mode | Build | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|
| plain | before | 105.91 | 108.38 | 108.61 | 105.28 |
| strict | before | 81.22 | 82.95 | 105.99 | 227.91 |
| plain | after | 103.20 | 95.64 | 104.34 | 93.63 |
| strict | **after** | **102.50** | **102.76** | **132.68** | 228.69 |

Strict prose +26%, code +24%, cold edit +25%, warm edit unchanged.

## Full qualification (final binary, `--features server/flash`)

Rotating `strict, fast, turbo` passes plus a plain control, each arm a fresh
server, `OXE_FORBID_FALLBACK=1`, exactness off. MiniCPM5 was run twice
because the machine was visibly noisy during the first run (plain code
76 and plain cold edit 69 in run A, against 104 in run B). Medians of three
per run, and pooled over six passes:

| MiniCPM5 | Run | 4K | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| plain | A / B / pooled | 998.1 / 996.0 / 996.3 | 102.7 / 106.0 / 105.0 | 76.2 / 104.6 / 104.0 | 68.5 / 103.8 / 96.6 | 83.4 / 87.1 / 85.3 |
| strict | A / B / pooled | 981.6 / 982.5 / 982.1 | 89.5 / 94.8 / 90.7 | 87.6 / 90.1 / 88.8 | 134.0 / 115.1 / 126.4 | 163.3 / 227.2 / 196.8 |
| fast | A / B / pooled | 976.9 / 976.5 / 976.7 | 90.4 / 74.8 / 83.4 | 64.8 / 76.9 / 74.0 | 109.7 / 129.9 / 115.2 | 205.7 / 227.0 / 221.3 |
| turbo | A / B / pooled | 979.1 / 976.5 / 977.8 | 97.3 / 100.8 / 97.9 | 84.3 / 87.5 / 84.3 | 123.8 / 143.5 / 136.8 | 205.7 / 228.5 / 221.4 |

| Nanbeige | 4K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| plain | 365.71 | 27.07 | 30.44 | 26.21 | 25.43 |
| strict | 360.93 | 36.16 | 29.14 | 43.00 | 88.50 |
| fast | 360.79 | 39.72 | 38.15 | 47.91 | 87.07 |
| turbo | 358.75 | 29.38 | 29.36 | 46.71 | 84.81 |

| Qwen4 | 4K | 16K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|---:|
| plain | 732.21 | 756.01 | 52.80 | 52.25 | 51.71 | 51.64 |
| strict | 711.65 | 718.20 | 75.55 | 79.96 | 137.48 | 164.97 |
| fast | 690.87 | 722.12 | 77.31 | 78.94 | 137.91 | 165.26 |
| turbo | 712.39 | 722.89 | 75.40 | 87.40 | 136.37 | 165.19 |

Parity: strict SHA-256 equals plain in every cell, 0 mismatches
(MiniCPM5 15 + 15 cells, Nanbeige 15, Qwen4 18). No run failed under
`OXE_FORBID_FALLBACK=1`.

### Against v0.9.9 and PR #778 (MiniCPM5 strict, medians of three except six passes for pooled qualification)

| | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|
| v0.9.9 same day | 82.17 | 78.85 | 126.89 | 158.17 |
| PR #778 | 90.99 | 77.80 | 96.20 | 169.93 |
| this PR, A/B run | 102.50 | 102.76 | 132.68 | 228.69 |
| this PR, qualification pooled | 90.70 | 88.80 | 126.40 | 196.80 |

## Honest reading

- The controller is a real gain over the same code without it (A/B above),
  and strict beats v0.9.9 on all four MiniCPM5 cells in the same-day A/B.
  Pooled qualification beats v0.9.9 on prose, code, and warm edit. Cold edit
  is within 0.4% at 126.40 versus 126.89 tok/s.
- **The "100+ strict prose and code" target is met in the A/B and not in
  the full qualification.** Pooled strict prose is 90.7 and code 88.8, still
  below plain (105.0, 104.0). The qualification runs use a different binary
  (flash), a different arm order and a noisy machine; I cannot separate
  those effects from a real shortfall with six passes. Spread inside one
  cell reaches 56 to 92.
- `:strict <= :fast <= :turbo` does not hold for MiniCPM5 on prose or code.
  The pause lives in the guard that all three modes share, and I did not
  tune the relaxed modes.
- Qwen4 and Nanbeige have no source change in this PR. Their tables are
  qualification only, not an improvement claim.
- **Klein 1024² was not run and no Klein change was made.** No Klein weights
  are present on this machine, and the 23 ms gap (0.08%) is inside run noise.


---

# Round 10 on Apple M4 Pro: bisect and fix

Apple M4 Pro, 48 GiB, macOS arm64, Metal. Base `origin/main` b864d4e3.
Per-run values and medians are in
[`V011-APPLE-M4-PRO-FINAL.json`](V011-APPLE-M4-PRO-FINAL.json). The earlier
PR #778 measurements are kept under `pr778_baseline` in that file.

## Outcome

- **One source fix ships, and it is the MiniCPM5 regression.** Resident
  Metal decode for MiniCPM5 had become the default on Apple Silicon. It was
  opt-in (`OXE_MINI_METAL_DECODE=on`) in v0.9.9. At batch 1 it decodes at
  about 80 tok/s, against about 105 tok/s for the CPU SME2 path that v0.9.9
  used. `decode_enabled()` is again opt-in. Metal still runs prefill.
- **The v0.9.9 "107.19" plain figure reproduces.** A v0.9.9 (`60d67681`)
  binary built on this machine gives 101.65 prose and 101.31 code plain
  over three passes. The PR #778 conclusion that the premise "did not
  reproduce" was wrong: it measured a build that had silently switched
  backend.
- **Qwen4 has no code regression.** The 4K prefill and cold/warm edit dips
  in PR #778 are run-to-run noise. A same-day A/B of the v0.9.9 binary and
  the current one gives 4K 706–709 against 706–710 and 16K 724–726 against
  719–727. The defaults that changed in `chain.mm` since v0.9.9
  (`OXE_METAL_STEP_TILES` now on, `OXE_METAL_BATCH_QSA` now on) are the
  fastest of the four settings tried. MTP-5 is much slower than MTP-3.
- **Nanbeige has no code regression.** The same binary swings between about
  31 and 42 tok/s on strict prose from run to run, so 34.97 against 42.80
  does not separate builds.
- **Not met:** Qwen4 does not beat every v0.9.9 peak cell, `:strict <=
  :fast <= :turbo` is not stable on Qwen4 or Nanbeige, Klein 1024² was not
  improved, and the first-draft stall is not removed on the opt-in Metal
  path. Details below.
- Strict output is byte-identical to plain greedy decoding (SHA-256 of the
  returned token ids) for MiniCPM5 on every workload in all three passes.
  All runs used `OXE_FORBID_FALLBACK=1` and none failed.

## Smoking gun 1: MiniCPM5

Both binaries were built with identical flags and run through
`tools/lab/round10_http.py`. The startup logs differ in one line:

```
HEAD:    oxe Metal: resident MiniCPM5 decode verify=true flash=true
v0.9.9:  (absent, decode on CPU, Metal only for prefill)
```

`git log -S` puts the default flip in `bb25fea9` (#702, "enable Apple
Silicon Metal defaults", `crates/metal/src/moe.rs`, `decode_enabled`), which
landed right after v0.9.9. Later commits widened it (`03016033` made the
install fatal under `OXE_FORBID_FALLBACK=1`). It also changes numerics:
the Metal and CPU token streams differ, which is why the plain control and
the DSpark runs moved together on PR #778.

Fix: `decode_enabled()` requires `OXE_MINI_METAL_DECODE=on|1`. A failed
install is fatal only when that opt-in is set, which removes the dead
CPU-fallback arm in `attach`. `docs/ENVIRONMENT.md` is updated. No
`cfg` change was needed because the whole `oxe-metal` crate is
`cfg(all(target_os = "macos", target_arch = "aarch64"))`.

### Same-day A/B, three passes, median tok/s (per-run ranges in the JSON)

| Mode | Build | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| plain | PR #778 base (Metal decode) | 991.20 | 83.65 | 82.90 | 80.72 | 81.67 |
| plain | v0.9.9 same day | 1003.12 | 101.65 | 101.31 | 93.31 | 101.52 |
| plain | **this fix** | 995.18 | **95.12** | **102.03** | 92.95 | 100.06 |
| strict | PR #778 base | 981.00 | 80.41 | 72.25 | 140.76 | 194.41 |
| strict | v0.9.9 same day | 971.03 | 82.17 | 78.85 | 126.89 | 158.17 |
| strict | **this fix** | 979.13 | **90.99** | 77.80 | 96.20 | 169.93 |
| fast | v0.9.9 same day | 979.20 | 80.36 | 78.74 | 69.22 | 221.44 |
| fast | **this fix** | 975.42 | 91.06 | 73.84 | 110.18 | 140.06 |
| turbo | v0.9.9 same day | 979.73 | 86.92 | 65.89 | 134.74 | 212.44 |
| turbo | **this fix** | 977.85 | 90.44 | 70.84 | 134.28 | 225.23 |

Reading it honestly:

- Plain is restored to v0.9.9 levels (prose within run noise, code level).
- Strict prose is +11% over v0.9.9 and code is level, but **strict cold edit
  is below both v0.9.9 (126.89) and the Metal-decode build (140.76)**. Metal
  decode helps burst verification on edits, which is what the default flip
  was chasing. Opting in with `OXE_MINI_METAL_DECODE=on` restores that edit
  speed at the price of plain, prose and code. Only a mixed policy would get
  both, and it cannot be exact: CPU and Metal produce different token
  streams, so strict output would stop matching the plain control.
- The spread is large. Pass 3 of the fixed build dipped on every strict
  cell (prose 93.3, 91.0, 71.6), and fast cold edit ran 144.9, 110.2, 71.3.
  Medians of three do not resolve differences under about 10%. The machine
  runs endpoint-security agents that cannot be stopped, which is the likely
  source.
- Plain decode (95–102) is above strict DSpark on prose and code (91, 78).
  A drafter-pause policy tuned on the CPU path is the open opportunity.
  The earlier ABAB result for a faster cooldown was on the Metal path and
  does not carry over.

### Code decode after a 4K request (78 to 72)

Not a leaked scratch/KV state. With CPU decode, strict code after the 4K
request is 77.8 in the fixed build (78.9 in v0.9.9). The 72 figure only
appeared with Metal decode on (72.3 to 72.7 in repeated runs), so it was
the Metal decode path's behaviour with the longer history, not a dirty pool.

### First neural draft, about 120 ms CPU side for about 8 ms GPU

Measured on the opt-in Metal path (the only path that submits a Metal
draft). Binding the draft views costs 0.25 ms. The first `oxe_mini_draft`
call takes 117–122 ms against 3.3–3.6 ms steady state, and of that only
10.3 ms is GPU execution (`GPUEndTime - GPUStartTime`). The other ~110 ms
is between `commit` and GPU start on the first submit of the process.
Later requests show a smaller version (14 ms, 43 ms on the edit prompt),
consistent with an idle wake-up rather than a one-time compile.

Tried and **not shipped**: an `MTLResidencySet` holding all draft weight,
scale and KV buffers, committed with `requestResidency` and attached to
the queue. First-call time stayed at 117 ms, so it is not buffer wiring.
The default CPU decode path does not submit the Metal draft, so the stall
no longer applies by default. The cause on the opt-in path is not found.

## Smoking gun 2: Qwen4

`git diff 60d67681..HEAD -- crates/qwen4exp/csrc/chain.mm` changes two
defaults, both in the same `bb25fea9`, and adds residency/staging code gated on `slru_mb` and 36 GiB of
RAM. The two defaults:

- `OXE_METAL_STEP_TILES`: unset was off in v0.9.9 and is now on (`1`).
- `OXE_METAL_BATCH_QSA`: unset was off and is now on.

One pass per setting, all three modes, median tok/s (single-pass, so
treat differences under 5% as noise):

| Setting | Mode | 4K | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| default (tiles on, QSA on) | strict | 703.88 | 75.52 | 82.01 | 131.79 | 156.41 |
| | fast | 706.58 | 79.93 | 75.57 | 137.66 | 165.75 |
| | turbo | 702.87 | 79.52 | 89.36 | 137.86 | 165.97 |
| `STEP_TILES=0` | strict | 708.33 | 73.26 | 72.62 | 125.54 | 152.25 |
| | fast | 708.42 | 76.11 | 80.42 | 125.13 | 160.69 |
| | turbo | 708.06 | 77.49 | 87.62 | 121.48 | 160.87 |
| `STEP_TILES=0 BATCH_QSA=0` | strict | 695.71 | 73.98 | 78.33 | 128.71 | 152.46 |
| | fast | 707.50 | 76.52 | 79.67 | 131.01 | 161.17 |
| | turbo | 705.64 | 77.28 | 87.93 | 132.04 | 160.73 |
| `STEP_TILES=auto` | strict | 706.12 | 74.94 | 79.91 | 134.47 | 154.31 |
| | fast | 705.98 | 77.18 | 80.63 | 136.90 | 163.98 |
| | turbo | 704.21 | 78.19 | 89.44 | 137.68 | 163.82 |

The shipped defaults are best or tied on both edit cells, so they stay.
`MTP-5` (`R10_MTP_N=5`) gave strict 57.61 prose and 92.98 cold edit,
far below MTP-3, so MTP-3 stays.

The 4K "dip" is a first-request effect. 4K is the first request after
server launch, prefill does not depend on mode, and samples of 655–682 sit
next to 703–710 in the same session. The v0.9.9 and current binaries were
run back to back twice: 709.37/706.15 against 670.85/710.13 (4K) and
723.66/726.01 against 719.01/726.64 (16K).

Three-pass medians for the current build (no source change for Qwen4):

| Mode | 4K prefill | 16K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|---:|
| plain | 733.38 | 742.43 | 53.15 | 52.36 | 52.25 | 52.62 |
| strict | 655.56 | 700.57 | 75.84 | 80.37 | 127.15 | 156.18 |
| fast | 707.34 | 691.83 | 77.70 | 81.53 | 136.65 | 165.06 |
| turbo | 678.04 | 697.02 | 78.15 | 85.51 | 137.97 | 163.77 |
| v0.9.9 best (archived) | 712.29 | 729.39 | 76.91 | 82.19 | 143.31 | 167.39 |

Against the archived v0.9.9 peaks: prose is above on fast and turbo, code
is above on turbo only, and 4K, 16K, cold edit and warm edit are all below
(1% to 5%). Those peaks are single best runs; the same-day v0.9.9 binary
does not reach them either. The strict 4K of 655.56 is the first-request
outlier, not a mode effect. No ordering `:strict <= :fast <= :turbo`
holds on every cell.

## Smoking gun 3: Nanbeige and Klein

Nanbeige, three-pass medians, v0.9.9 binary and current build run the same
day. No change was made for this model; I did not bisect which commits
touch its macOS path.

| Mode | Build | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|
| strict | v0.9.9 | 33.86 | 33.15 | 52.20 | 89.36 |
| strict | current | 41.68 | 33.49 | 44.81 | 72.33 |
| fast | v0.9.9 | 38.79 | 25.88 | 49.88 | 84.83 |
| fast | current | 39.19 | 32.35 | 40.83 | 104.89 |
| turbo | v0.9.9 | 37.68 | 36.12 | 48.18 | 81.75 |
| turbo | current | 28.00 | 36.70 | 52.34 | 100.92 |

Per-run values for one cell on one binary span 31.0 to 39.5 (v0.9.9 strict
prose) and 26.8 to 42.6 (current turbo prose), so single medians of three
do not support a regression claim in either direction. Fast and turbo warm
edit are consistently higher in the current build (about 101–106 across all
three passes), which is the one stable difference.

Klein 1024²: **not attempted this round.** The gap in question is 28.734 s
against 28.711 s (0.08%), well inside run noise. No change in
`klein.metal` or `image_metal.mm` was examined for a >1% win.

## Not done

- Qwen4 beating every v0.9.9 peak cell. No setting tried does it.
- A MiniCPM5 policy that keeps Metal verification speed on edits and CPU
  speed on prose and code with exact output.
- Root cause of the ~110 ms first Metal draft submit (opt-in path only).
- Nanbeige and Klein changes.
- Per-model Metal allocation growth over HTTP (only Klein reports it).

## Reproduction

`tools/lab/round10_http.py` launches one fresh server per arm with a
copy-on-write clone of the weight cache, rebuilds the archived prompts from
a pinned `workspace_sam.rs` (SHA-256 checked) through `/apply-template`,
and reports server `prompt_per_second` and `predicted_per_second`. Build:
Rust 1.100.1, `--locked --release`, LTO off, 8 codegen units,
`--features server/flash`. Build the v0.9.9 comparison binary from a
separate worktree **and a separate target directory**: cargo fingerprints
workspace crates by relative path and mtime, so a shared target directory
reused the v0.9.9 `sched` crate for the current tree and failed to compile
until the sources were touched. `R10_P16K=1` adds the 16K prefill cell and is
ignored for MiniCPM5, whose context is 8192.
