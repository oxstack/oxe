# Apple M2 Round 9 qualification

**8/8 workloads met strict ≤ fast ≤ turbo in the 4,352-position rerun on the final build.** All 48 strict text hashes matched plain decoding, plus 12/12 on summaries. There was no swap configured. VmSwap was zero across all 264 E snapshots and all 1,212 snapshots in the receipts.

**Zero regressions remain unverified.** Final prefill rates were lower than the v0.9.9 archive on both models. Nanbeige warm edit fast and turbo were 38.97 and 39.27 tok/s, slightly below the Round 8 pooled rates of 39.04 and 39.28. MiniCPM5 summary also ran faster in fast than turbo at 32.93 versus 32.15 tok/s. The 512-position run on the same build reached 6/8. MiniCPM5 fast trailed strict on code and cold edit. Keep replay opt-in.

This v0.11.0 preview starts at [unified main](https://github.com/oxstack/oxe/commit/3ad3bf3f3ff04bb9dfa69b84b330ad2f3d726095). The workspace version is still 0.9.9. The [receipts](V011-ROUND9-APPLE-M2-FINAL.json) cover CPU chat on Apple M2, Linux aarch64, 16 GiB and a separate Vulkan test. The original eight comparisons are prose, code, cold and warm edit on each model. Summary and prefill are additional measurements.

| Preview | Code | PI target | Scope | Original workloads ordered |
|---|---|---:|---|---:|
| A | [b6f2430f](https://github.com/oxstack/oxe/commit/b6f2430f268d36ff557a4e21aee360842876fb49) | 72 °C | Both models and 4K prefill | 3/8 |
| B | [29dac923](https://github.com/oxstack/oxe/commit/29dac9238b0d6dec9b28cf61381d47d1c20a677f) | 78 °C | Both models, short requests | 6/8 |
| C | [5e89c4bd](https://github.com/oxstack/oxe/commit/5e89c4bd3f5f82e6efef288506db7966a329ff95) | 78 °C | Both models, short requests | 6/8 |
| D | [6b2f3ba0](https://github.com/oxstack/oxe/commit/6b2f3ba0dcfe1f39504ee9fe59cae81a25dab4ec) | 78 °C | Both models, 512 positions | 6/8 |
| E | Same as D | 78 °C | Both models and 4K prefill, 4,352 positions | 8/8 |

E uses one executable for all measurements. D and E have identical source. Their ordering changed with the context allocation and run conditions. The PI setting and the code both changed between A and B, so their difference cannot be credited solely to code. [Round 8](V011-ROUND8-M2-LINUX-AUDIT-FIXES-AND-MONOTONIC-MEGA-1.md) pooled two mirrored passes with a 4,352-position context and no summary request.

## Version comparison

Rates are tokens per second. Prefill covers the entire uncached inventory prompt. The other columns measure generated tokens over server prediction time. [v0.9.9](V099-APPLE-M2-LINUX-FINAL.md) used SAM for MiniCPM5 and DFlash2 for Nanbeige. No v0.10.x release, tag or corresponding Apple M2 measurements were available. A dash denotes missing evidence. Prompt sizes, speculation and process lifetimes differ across versions, so these figures cannot isolate the effect of the patch.

### MiniCPM5-15B-A2.5B Q4_K_M

| Build | Mode | 4K prefill | Summary | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|---:|
| v0.9.9 | strict | 85.32 | — | 12.46 | 13.22 | 7.23 | 63.23 |
| v0.9.9 | fast | 92.42 | — | 14.65 | 14.21 | 9.48 | 72.13 |
| v0.9.9 | turbo | 95.36 | — | 15.11 | 17.63 | 11.35 | 75.00 |
| v0.10.x | strict | — | — | — | — | — | — |
| v0.10.x | fast | — | — | — | — | — | — |
| v0.10.x | turbo | — | — | — | — | — | — |
| Round 8 | strict | — | — | 18.42 | 28.07 | 31.40 | 73.82 |
| Round 8 | fast | — | — | 19.59 | 31.04 | 29.38 | 83.87 |
| Round 8 | turbo | — | — | 20.35 | 31.59 | 29.97 | 91.09 |
| v0.11.0 preview A | strict | 37.67 | 23.26 | 20.63 | 39.03 | 37.12 | 71.54 |
| v0.11.0 preview A | fast | 37.84 | 24.46 | 20.39 | 37.90 | 40.59 | 81.86 |
| v0.11.0 preview A | turbo | 38.38 | 24.63 | 24.14 | 43.01 | 40.45 | 89.78 |
| Preview B | strict | — | 32.69 | 22.73 | 36.94 | 44.14 | 72.10 |
| Preview B | fast | — | 32.71 | 26.54 | 41.44 | 40.48 | 81.91 |
| Preview B | turbo | — | 29.48 | 31.92 | 42.03 | 48.15 | 89.65 |
| Preview C | strict | — | 30.84 | 23.25 | 32.63 | 37.69 | 72.12 |
| Preview C | fast | — | 32.55 | 24.62 | 36.55 | 43.80 | 81.84 |
| Preview C | turbo | — | 32.52 | 30.33 | 43.27 | 45.92 | 89.24 |
| Preview D | strict | — | 30.65 | 24.60 | 39.37 | 44.57 | 72.14 |
| Preview D | fast | — | 31.15 | 27.19 | 38.61 | 41.15 | 81.63 |
| Preview D | turbo | — | 32.51 | 28.58 | 42.20 | 43.07 | 89.77 |
| Preview E | strict | 49.02 | 29.01 | 25.03 | 32.47 | 37.03 | 73.95 |
| Preview E | fast | 48.84 | 32.93 | 26.41 | 32.71 | 39.84 | 84.07 |
| Preview E | turbo | 49.59 | 32.15 | 30.20 | 40.58 | 40.32 | 92.85 |

### Nanbeige4.3-3B Q6_K

| Build | Mode | 4K prefill | Summary | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|---:|
| v0.9.9 | strict | 49.29 | — | 10.32 | 19.88 | 9.25 | 38.92 |
| v0.9.9 | fast | 49.04 | — | 10.62 | 19.73 | 12.30 | 10.15 |
| v0.9.9 | turbo | 49.37 | — | 11.11 | 19.90 | 11.77 | 10.14 |
| v0.10.x | strict | — | — | — | — | — | — |
| v0.10.x | fast | — | — | — | — | — | — |
| v0.10.x | turbo | — | — | — | — | — | — |
| Round 8 | strict | — | — | 6.12 | 11.66 | 9.23 | 29.24 |
| Round 8 | fast | — | — | 6.21 | 15.42 | 12.34 | 39.04 |
| Round 8 | turbo | — | — | 6.58 | 14.98 | 14.56 | 39.28 |
| v0.11.0 preview A | strict | 21.86 | 10.81 | 5.97 | 11.98 | 8.63 | 33.13 |
| v0.11.0 preview A | fast | 21.88 | 10.19 | 5.92 | 15.13 | 13.27 | 39.01 |
| v0.11.0 preview A | turbo | 21.89 | 10.76 | 6.22 | 14.08 | 14.04 | 39.28 |
| Preview B | strict | — | 13.53 | 7.36 | 14.36 | 10.40 | 33.13 |
| Preview B | fast | — | 13.43 | 7.94 | 18.19 | 16.19 | 38.72 |
| Preview B | turbo | — | 14.40 | 8.21 | 17.50 | 17.61 | 39.29 |
| Preview C | strict | — | 13.77 | 7.42 | 14.21 | 10.28 | 33.21 |
| Preview C | fast | — | 14.27 | 7.90 | 18.31 | 14.78 | 39.07 |
| Preview C | turbo | — | 14.22 | 7.64 | 18.08 | 17.33 | 39.32 |
| Preview D | strict | — | 12.70 | 7.12 | 13.57 | 9.84 | 33.23 |
| Preview D | fast | — | 13.00 | 7.70 | 17.66 | 15.20 | 39.10 |
| Preview D | turbo | — | 13.74 | 7.79 | 18.19 | 17.27 | 39.32 |
| Preview E | strict | 22.14 | 13.29 | 7.15 | 14.19 | 10.17 | 33.14 |
| Preview E | fast | 22.09 | 13.75 | 7.81 | 18.13 | 14.53 | 38.97 |
| Preview E | turbo | 22.11 | 13.95 | 8.05 | 18.59 | 16.78 | 39.27 |

## Why the policies changed

On unified main, MiniCPM5 accepted one token from a 23-token proposal immediately after a copy in each relaxed cold edit. Depth six can unlock a much wider tree. A capped the next probe after a copy. B bounded all short relaxed probes to five tokens and used four after a complete turbo hit of at least three tokens. On B, five of six fast cold edits accepted 14 tokens, while every turbo edit accepted 15. C extended the four-token continuation to fast. A miss returns selection to the cost curve. This controller applies to short greedy requests without full prompt reuse when depth control is enabled.

Nanbeige code filled four five-token blocks before a partial final block. A wider eight-row trial increased rejected work. A smaller static draft head still needed five verification steps. A stopped the proposal before the first special token. B kept that row so the target could finish the block. A 16-row live continuation accepted just one token in profiling. Short adjacent live copies wider than eight rows now need a 32-token match. With half or fewer proposals accepted, the draft budget drops to three after 12 proposals in fast or eight in turbo. That limit lifts after recovery or a copy.

The Nanbeige code pilot showed how dropping just the fifth candidate could leave the next anchor with zero accepted proposals. C fills one unused lane of a six-row linear turbo block from an existing child on the same path. It leaves branches intact and stops at the first special token. All six C turbo code responses accepted 23/23, yet median throughput still trailed fast by 0.23 tok/s. D limits the extension to requests with no prior rejection. Every proposed token still goes through target verification. Sampled verification and strict prefill are unchanged.

Two exploratory builds were dropped before completing the Nanbeige matrix. The first used 4,352 positions. MiniCPM5 fast warm edit had 1,020, 378 and 1,262 major faults on three of six requests despite accepting all 20 proposals each time. Its median was 65.94 tok/s. Switching to 512 positions reduced the reported MiniCPM5 KV allocation from 0.12 to 0.01 GiB. On the second build, fast beat turbo on both code and cold edit. Both trials predate the final lane policy and are excluded from the reported medians.

## Reproduction

Use Rust 1.100.1, release profile, target CPU apple-m1, 16 codegen units, LTO disabled and debug info disabled. Run the checkout binaries on loopback with four performance cores, file-backed weights, Forge off, microbatch 64, greedy sampling, no thinking, draft depth seven and output limit 96. OS file cache is shared. Use the PI target from the build table. The harness checks the hottest zone every 250 ms during requests and records cumulative process pause counts and process memory after each response.

Run [isolated_modes.py](../../tools/lab/m2/isolated_modes.py) once per command for each model. Use mini with MiniCPM5-15B-A2.5B Q4_K_M and DSpark, then nano with Nanbeige4.3-3B Q6_K and DFlash2 Q4_K_M. Run long tests in reverse model order.

```sh
export OXE_EV_DEPTH=1 OXE_DSPARK_LOG=1 OXE_FORBID_FALLBACK=1
export OXE_THERMAL_PI_TARGET_C=78  # Use 72 for A
export OXE_M2_REPLAY_K14=1
python3 -I tools/lab/m2/isolated_modes.py "$model" "$target" "$draft" \
  --short --context 512 --summary --resident --arms plain \
  strict fast turbo turbo fast strict fast turbo strict strict turbo fast turbo strict fast fast strict turbo
python3 -I tools/lab/m2/isolated_modes.py "$model" "$target" "$draft" \
  --long --arms strict fast turbo fast turbo strict turbo strict fast
```

Plain runs without a draft in a separate process. Every short speculative arm has a fresh session on a shared resident server and starts with a strict prime. Only the repeated edit requests prompt reuse. Each six-arm pass contains two observations of each mode in mirrored order. Divide total predicted tokens by total prediction seconds per mode per pass and take the median of three passes. Long arms each start their own process with 4,352 positions, prime and run one inventory request. Use the median of three whole-prompt rates per mode. Strict parity compares SHA-256 of response text against the corresponding plain response. It does not establish token-level or cross-backend equivalence. Relaxed modes can change output.

## Thermal and memory checks

On E the PI target was 78 °C. The nine MiniCPM5 inventory runs logged 25–30 pauses each and peaked at 82.138 °C. Nanbeige recorded 31–33 pauses and peaked at 82.264 °C. The maximum spread between alias medians was 0.75 tok/s on MiniCPM5 and 0.05 tok/s on Nanbeige. All 18 inventory answers matched the expected word. Both models used strict prompt processing regardless of decode alias. No thermal shutdown or failed request occurred. These short observations do not establish a sustained thermal limit.

At 72 °C the PI loop recorded 28–31 pauses per MiniCPM5 inventory and 32–33 per Nanbeige inventory, including the prime. The three A prefill medians varied by less than 2% across aliases on each model. MiniCPM5 processed 4,082 tokens per prompt and Nanbeige 4,106. All 18 responses returned the requested object in two output tokens. The first MiniCPM5 inventory incurred 498,412 major faults and ran at 31.05 tok/s. Request-wide faults include prefill. In A, the highest sampled zone reached 79.236 °C on MiniCPM5 and 82.159 °C on Nanbeige during the inventory series. A target is not a ceiling. Pause counts demonstrate activity but do not establish steady-state temperature regulation.

* MiniCPM5 E short requests peaked at 79.200 °C and 8.997 GiB process high-water RSS.
* Nanbeige E short requests peaked at 84.723 °C and 4.314 GiB process high-water RSS.

All qualification processes ran with the fallback guard enabled. There were no instrumented fallback failures. Only repeated edits reported cached prompt tokens. The opt-in draft controller can choose a single target step. This is a scheduling decision. The fallback guard only covers instrumented backend transitions.

## Device and live checks

The installed Vulkan 1.4.363 driver identifies itself as a Honeykrisp derivative. On the final build, the Fq3p5 eight-row projection at K=2,048 and N=16,384 matched all 131,072 reference values with maximum absolute error zero. The M=8 ABBA times in µs were 1,407.28 / 1,538.62 / 1,546.19 / 1,388.32 for Q6_K / Fq3p5 / Fq3p5 / Q6_K. Fq3p5 was slower. This synthetic projection does not measure end-to-end chat.

```sh
cargo test --release --locked -p oxe-gpu --features jit,hyperdrive --lib fitq_projection_abba -- --ignored --nocapture
python3 -I tools/lab/m2/serve_smoke.py "$target"
```

The supervised Nanbeige loopback check on D exercised strict, fast and turbo, a cached second turn, streaming, schema-constrained JSON, disconnect recovery, strict replay, slots and metrics. The disconnected slot returned to idle in 152 ms. Both CLI status JSON and a CLI chat requesting 42 passed.

## Verification

Rust 1.100.1 passed `cargo fmt --all -- --check` and `cargo clippy --locked --workspace --exclude qwen4exp --all-targets -- -D warnings`. The CLI runtime environment scrubbing test, two environment documentation tests, 25 server startup tests, 14 short server tests, six short model tests and five thermal tests passed. The tree scan found no secrets or SDK material.

Each receipt records the measured commit, context, target temperature, per-pass rates and request data in execution order. Prime requests always use strict mode. Their arm field identifies the following workload. For each model, the six strict responses per case are compared to the independent plain control from the same run. The three passes do not establish a statistical guarantee. For example, MiniCPM5 code fast trailed strict on the first and third E passes despite the ordered medians.
