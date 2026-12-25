# Round 9 on Apple M4 Pro

Development measurements for v0.11.0 on Apple M4 Pro, 48 GiB, macOS arm64,
Metal, from `origin/main` 3ad3bf3f (Rounds 1–8 unified). The workspace
version remains 0.9.9. Raw per-pass data is in
[`V011-ROUND9-APPLE-M4-FINAL.json`](V011-ROUND9-APPLE-M4-FINAL.json).

## Outcome

- **MiniCPM5 `:turbo` deficit: root cause found and fixed.** Relaxed
  acceptance (`relax_delta` 1.1 after `for_router(16)` clamp from 1.9) on
  the macOS arm64 fixed-DSpark target moved the stream away from the
  drafter's proposals. Setting it to 0 for `:turbo` on macOS arm64 raised
  turbo sequence matches from 4–5/10 to 10/10 in every pass and turbo from
  97.83 to 99.12 tok/s (median).
- **Clean `:strict <= :fast <= :turbo` is not achieved on MiniCPM5.** After
  the fix turbo is level with strict, but the five-pass medians are
  strict 99.74, fast 101.16 and turbo 99.12. Calls per request are now
  equal across modes and per-call cost differs by about 1%, so the Metal
  path gets no speed from turbo policy. The remaining gap is within the
  ±2% pass-to-pass spread. Closing it needs a mechanism that makes a
  turbo target pass cheaper, which this round did not find.
- **Nanbeige ordering is not reproducible and no policy cause exists.**
  Modes make near-identical calls (46/46/46 on prose in one pass, 4/4/4
  on the 4K copy in all), yet the same arm varies by up to 33% between runs. Over eight
  identical-code passes the medians are strict 34.42, fast 34.11 and
  turbo 35.50, so fast sits below strict. Seven and six worker threads
  did not reduce the spread.
- **Qwen4 is ordered** over six identical-code passes (98.58, 98.67,
  103.45), but fast over strict is +0.1%, which is not a distinguishable
  margin.
- Strict parity, zero fallbacks and zero steady-state Metal growth held
  everywhere.

## Protocol

Same as Round 8: Rust 1.100.1, locked release, incremental compilation
off, LTO off, eight codegen units. The ignored `native_metal_modes_abba`
test ran in a fresh process per pass with `OXE_METAL=auto`,
`OXE_PREWARM=1`, `OXE_FORBID_FALLBACK=1`, eight threads and a 5,120
context. Each pass runs plain, strict, fast, turbo and the reverse order
over five prompts and reports 640 retained tokens per mode. Strict arms
assert equality with plain greedy decoding on the same backend. Rates are
tok/s from summed decode time. Medians are across passes. Every pass ran
on an otherwise idle machine; passes that overlapped another job's
compilation were discarded and rerun.

## Medians before and after

Before is the unmodified `3ad3bf3f` binary, three passes. After is this
branch. The Qwen4 and Nanbeige code paths are unchanged, so differences
in those rows are run-to-run noise.

| Model | Build | Passes | Plain | Strict | Fast | Turbo | Fast matches | Turbo matches |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | before | 3 | 76.93 | 100.34 | 100.43 | 97.83 | 9–10/10 | 4–5/10 |
| MiniCPM5 | after | 5 | 77.03 | 99.74 | 101.16 | 99.12 | 10/10 | 10/10 |
| Nanbeige | before | 3 | 29.93 | 34.69 | 33.10 | 33.65 | 10/10 | 10/10 |
| Nanbeige | after | 5 | 26.38 | 34.14 | 35.13 | 36.01 | 10/10 | 10/10 |
| Nanbeige | pooled | 8 | 26.91 | 34.42 | 34.11 | 35.50 | | |
| Qwen4 | before | 3 | 50.64 | 99.33 | 99.12 | 104.25 | 10/10 | 8/10 |
| Qwen4 | after | 3 | 49.48 | 95.34 | 98.23 | 102.97 | 10/10 | 8/10 |
| Qwen4 | pooled | 6 | 49.97 | 98.58 | 98.67 | 103.45 | | |

Strict 320-token SHA-256, identical to Round 8 for all three models:

- MiniCPM5 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`
- Nanbeige `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`
- Qwen4 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

Prefill, cold edit and warm edit (ms, after build, medians):

| Model | 4K prefill | Cold edit | Warm edit |
|---|---:|---:|---:|
| MiniCPM5 | 4,110.7 | 750.1 | 246.6 |
| Nanbeige | 12,045.8 | 2,175.5 | 1,798.1 |
| Qwen4 | 5,331.2 | 1,176.0 | 809.4 |

Warm edit has five-pass spreads of 235–301 ms on MiniCPM5 and one
2,001 ms outlier on Qwen4, so treat single values as indicative.

## MiniCPM5 root cause

`set_fast_mode_inner` treats `:fast` on the 16-expert DSpark target as
"fixed": it forces `relax_delta` to 0, a router floor of 14 and exact
attention and weights. `:turbo` skipped that guard. One-factor probes on
a temporary build, three passes each, turbo medians in tok/s:

| Turbo change | Strict | Fast | Turbo | Turbo matches |
|---|---:|---:|---:|---|
| `relax_delta` = 0 | 99.84 | 100.67 | 101.22 | 10/10 each pass |
| no vocabulary cap | 99.60 | 100.04 | 98.04 | 5, 5, 6 |
| exact attention and weights | 95.95 | 97.78 | 97.06 | 5, 5, 4 |
| router floor 14, tau 0.025 | 98.85 | 98.40 | 96.66 | 4, 5, 6 |

Only relaxation mattered. The shipped change sets `relax_delta` to 0 for
`:turbo` on this target and leaves the other turbo knobs. The probe
build's turbo median (101.22) was 2.1 above the final build's (99.12)
with the same behaviour, which shows the size of the noise floor.

## Rejected experiments

- Router floor for turbo alone: no effect (96.66 against 97.83 before).
- Nanbeige at 7 and 6 workers: medians 28.09 and 27.37 plain, spread
  unchanged. Workers already run at user-interactive QoS and the machine
  has 8 performance cores.

## Allocation checks

Each pass records 40 decode intervals. Nonzero intervals are the same
warm-up arms as Round 8 and no others. Qwen4 recorded 2,679,996,416 B,
62,914,560 B and 21,299,200 B. MiniCPM5 recorded 170,000,384 B and
250,806,272 B. Every Nanbeige interval and every other interval was 0 B.

## Klein 1024² and VAE

Ignored release `resident_projection_trajectory` in `image-flow` with
`metal-fixtures`: a seeded synthetic fixture with four Euler steps and a
resident synthetic VAE. It has no `:fast` or `:turbo` variants, so no
per-mode wall times exist. Three runs matched both Round 7 digests with
0 B net growth.

| Seconds | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| DiT | 27.250 | 27.631 | 27.595 |
| VAE | 1.462 | 1.459 | 1.460 |
| Total | 28.714 | 29.093 | 29.058 |

- Latent `12b8cee19d16b36af5499b04a90bf80d17397116f343b5a72a7bacdf037445df`
- RGB `7f1ba0a8ebb42e3dc3e5acc876d8f8aa27f50cb137e4ebb676c69b7046ff08db`

One run met 29 s. The mean was 28.955 s. This is not a real FLUX.2
checkpoint, so no PNG comparison was made.

## Integration

- `oxe-server` on loopback with MiniCPM5 and resident DSpark at context
  5,120, fallback forbidden. Strict, fast, turbo and strict chat calls
  returned HTTP 200 with 32 tokens at temperature zero and the same text
  digest. Streaming reached DONE. Health, slots and metrics returned 200.
  SIGTERM stopped it. Answers arrived in `reasoning_content`.
- `oxe chat` against that endpoint returned a reply with exit 0.
  `oxe status` returned 404 against a bare engine, which is expected
  because it targets the supervisor.
- `oxe tune` exits 2 on macOS ("CPU kernel tuning requires Linux
  ARM64"). It was not qualified here.
- Arcade: 80 of 80 tests and a release build pass. The tracked
  `apps/oxe-arcade/Cargo.lock` was stale on main (a missing `sched`
  entry), so `--locked` failed before this change. The 8-line update is
  included.

## Hygiene

Rust 1.100.1 passed workspace formatting, locked all-target Clippy with
warnings denied (excluding `qwen4exp`), both environment documentation
tests, the CLI runtime environment scrubbing test, all 25 startup checks
and the 36 `oxe_engine` unit tests. The repository scan found no SDK
material or secrets in 2,602 tracked files.

## Reference: v0.9.9 on the same machine

[`V099-APPLE-M4-PRO-FINAL.md`](V099-APPLE-M4-PRO-FINAL.md) measured the
released v0.9.9 through HTTP requests, three-run medians. This round
measured the engine in-process in alternating arms, so the two are not
comparable as ratios. For orientation only, v0.9.9 showed MiniCPM5 at
77.03 (strict), 82.64 (fast) and 85.95 (turbo) tok/s on prose (with
100%, 19.97% and 59.01% token agreement pooled across all five tasks;
prose-only agreement was 100%, 18.8% and 29.7%). The repository has no
v0.10.x Apple M4 Pro note to compare against.
