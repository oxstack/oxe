# Round 10 on Apple M4 Pro

Apple M4 Pro, 48 GiB, macOS arm64, Metal. Base `origin/main` 0c06c265
(Round 9 included). Raw medians and per-run values are in
[`V011-APPLE-M4-PRO-FINAL.json`](V011-APPLE-M4-PRO-FINAL.json).

## Outcome

- **No source change ships.** Every optimization tried was either
  inert or a regression in A/B runs, so this PR adds the measurement
  harness, this note and the JSON only. The Round 10 targets (MiniCPM5
  +30–50%, new records on most cells) were **not met**.
- **The MiniCPM5 premise did not reproduce.** v0.9.9 reported plain
  decode at 107.19 prose and 101.38 code from one control run. On this
  machine plain decode is 83.65 and 82.90 tok/s. DSpark strict is
  level with plain on prose (80.4 against 83.7 over three passes) and
  13% below it on code (72.3 against 82.9). Plain decode is the
  ceiling for any "pause the drafter" policy, so the 107 targets are not
  reachable that way. Edits are where DSpark pays: 140.8 cold and
  194.4 warm strict against 80.7 and 81.7 plain.
- **Qwen4 `:fast` prose 42.30 did not reproduce.** All three Qwen4 modes
  are in the 70–78 band on current main.
- Strict output is byte-identical to plain greedy decoding (SHA-256 of
  the returned token ids) on every workload, all three models, all
  three passes. No request failed under `OXE_FORBID_FALLBACK=1`.
- Klein 1024² synthetic: 28.734, 29.068 and 28.978 s, identical latent and
  RGB digests to Rounds 7 and 9, 0 B growth. The 28.711 s record was
  not beaten.
- Not re-measured: per-model Metal allocation growth over HTTP (the
  server does not expose it). Only the Klein gate reports it.

## Three-pass medians (tok/s, higher is better)

Rotation strict→fast→turbo, fast→turbo→strict, turbo→strict→fast. One
`--spec-type none` launch per model as the plain control.

### MiniCPM5 Q4_K_M + DSpark

| Mode | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| plain | 991.20 | 83.65 | 82.90 | 80.72 | 81.67 |
| strict | 981.00 | 80.41 | 72.25 | 140.76 | 194.41 |
| fast | 976.15 | 81.49 | 74.01 | 139.64 | 201.49 |
| turbo | 973.72 | 81.43 | 72.52 | 136.97 | 204.86 |
| v0.9.9 strict | 984.42 | 77.03 | 78.28 | 124.93 | 188.99 |
| v0.9.9 best | 984.42 | 85.95 | 82.18 | 130.23 | 203.79 |

Against v0.9.9 strict: prose +4.4%, cold edit +12.7%, warm edit +2.9%,
code −7.7%, prefill −0.3%. `:strict <= :fast <= :turbo` holds only on
prose and code (fast over strict), not on prefill or cold edit.

### Qwen4-35B-A3B UD-Q4_K_S, built-in MTP-3

| Mode | 4K prefill | 16K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|---:|
| plain | 726.89 | 743.76 | 51.62 | 51.58 | 51.07 | 51.25 |
| strict | 706.27 | 696.48 | 75.44 | 80.05 | 132.05 | 156.23 |
| fast | 674.80 | 693.11 | 73.44 | 78.52 | 129.89 | 155.03 |
| turbo | 682.12 | 693.68 | 69.86 | 88.24 | 135.57 | 158.55 |
| v0.9.9 best | 712.29 | 729.39 | 76.91 | 82.19 | 143.31 | 167.39 |

Below the archived peaks on every cell except turbo code (+7%). A
separate three-pass run of the same binary earlier in the session gave
fast prose 77.69, turbo prose 77.28, cold edit 138.5 and warm edit 165.2,
so run-to-run spread is about ±5% and mode ordering is not stable.

### Nanbeige4.3-3B Q6_K + DFlash2, depth 7

| Mode | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| plain | 367.94 | 23.61 | 20.99 | 29.39 | 28.08 |
| strict | 344.78 | 34.97 | 33.33 | 40.93 | 78.60 |
| fast | 350.66 | 34.05 | 33.51 | 42.28 | 90.50 |
| turbo | 345.76 | 34.77 | 33.08 | 38.48 | 82.73 |
| archived targets | >340 | >42.8 | >41.5 | >59.3 | >93.9 |

Only 4K prefill clears its target. The other cells are 15–30% under the
archived peaks, which came from a different Nanbeige build.

## What was investigated on MiniCPM5

1. **First draft call.** The first neural draft after startup costs
   116–128 ms wall but only 7.8–11.6 ms of GPU time
   (`OXE_METAL_RESIDENT_PROFILE=wall`), so the cost is CPU side. Binding
   and running the draft once at load took the same ~120 ms, yet the first
   real draft still cost ~120 ms afterwards, so a load-time warm-up does
   nothing and was dropped. The first plain decode token after idle shows
   a similar, smaller penalty, and a 3 s idle gap costs plain and strict
   about 5% each. This looks like idle wake-up rather than DSpark, but the
   cause is unconfirmed.
2. **Code after a 4K request.** Strict code decode is 78.1 alone and 79.5
   after a short prose request, but 71.6–72.6 after a 4K request, in
   repeated runs. Prose is unaffected. Traces show 28 neural steps
   committing 52 tokens (about 13.4 ms/token against 12 plain) after the
   4K request against 9 steps alone. The cause is not found.
3. **Policy knobs.** `OXE_DSPARK_CONF_THRESH` 0.5/0.8/0.9 and
   `OXE_DSPARK_TREE=0` were all within noise of default.
4. **Faster plain-cooldown trigger** (4 rounds, 3 losses instead of 8 and
   4). ABAB against base: prose 80.5 → 75.8, code unchanged, so reverted.

## Not done

- No fix for the code-after-4K regression or the first-request penalty.
- The `witness_mask`/`verify_copy` suggestion from a sibling machine
  concerns the CPU verify path. MiniCPM5 on Metal verifies through the
  resident Metal burst, so it was not exercised here and not changed.
- No Nanbeige or Qwen4 optimization was attempted.

## Reproduction

`tools/lab/round10_http.py` launches one fresh server per arm with a
copy-on-write clone of the weight cache, rebuilds the archived prompts
from the v0.5.18 `workspace_sam.rs` (SHA-256 checked) through
`/apply-template`, and reports server `prompt_per_second` and
`predicted_per_second`. Build: Rust 1.100.1, `--locked --release`,
LTO off, 8 codegen units, `--features server/flash`.
