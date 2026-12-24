# V011-ROUND6-M2-LINUX-CURE-INVERSIONS-AND-DOGFOOD-MEGA-1

Apple M2, 16 GiB, Linux aarch64, Honeykrisp Vulkan 1.4. Preview experiments only. Do not publish these figures as release benchmarks.

The merge at `a0e861d77bbf74118f3bd1f2cde5bd4a9839fb0d` preserves Year 4 `104b795424dcf7162a0aa70afa4ab6a7f0028a21` and PR 761 `5133e560d870f703216095142dac60acf8489163`, which already includes main `65b6d464`. The merge keeps the guarded replay hook, shared thermal sensor, cancellation and pause counters. The implementation and harness at `c84890ff9acbac6e177430457f3dafcf41c912ea` supplied the first measurements. Replay and dispatch trials use `d5f0e00b49d8ecf88140656ffd1cf1502b0dfa47`.

Built with Rust 1.100.1, release, target CPU apple-m1, LTO off, 16 codegen units and no debug info. No swap configured. All tests used checkout binaries on loopback with ephemeral ports.

## Short calls before router changes

Run `tools/lab/m2/isolated_modes.py` with the target and draft, `--short`, `OXE_EV_DEPTH=1`, `OXE_DSPARK_LOG=1`, `OXE_FORBID_FALLBACK=1` and `OXE_THERMAL_PI_TARGET_C=72`. Both phases use four performance cores, file-backed weights and Forge off. Context 4352, microbatch 64, greedy, no thinking, seven draft tokens, max output 96. Each arm starts a new process with a strict prime. The sequence is plain without a draft, then strict, fast, turbo, turbo, fast, strict. Cases run in table order, with KV reuse only on the repeated edit. This measures application behavior including cache and temperature variation.

Each pair gives the two observations in execution order. Decode is the server's predicted time rounded to µs. Draft and verify are differences in driver counters over generation, rounded to µs. Other work includes ordinary decode, scheduling, pacing and token handling. Rates divide total predicted tokens by total predicted seconds. Response text SHA-256 matched plain in 16/16 strict comparisons excluding primes. This tests these greedy responses only. Both models had zero VmSwap across all 70 snapshots. Peak VmHWM was 9,406,480,384 and 4,632,248,320 bytes respectively. Short-request peaks reached 74.856 and 85.363 °C.

### MiniCPM5-15B-A2.5B Q4_K_M with DSpark

| Case | Mode | Output tokens | Decode µs | Draft µs | Verify µs | tok/s |
|---|---|---:|---:|---:|---:|---:|
| prose | strict | 33 / 33 | 2710791 / 2513185 | 336257 / 235581 | 204206 / 948291 | 12.63 |
| code | strict | 19 / 19 | 1644496 / 919961 | 70072 / 102005 | 862141 / 669723 | 14.82 |
| cold | strict | 22 / 22 | 1356767 / 1322053 | 69873 / 70030 | 1005537 / 991838 | 16.43 |
| warm | strict | 22 / 22 | 301822 / 300653 | 0 / 0 | 259697 / 257354 | 73.03 |
| prose | fast | 34 / 34 | 2449579 / 2288263 | 336939 / 298745 | 182274 / 1806692 | 14.35 |
| code | fast | 19 / 19 | 1137566 / 712422 | 97371 / 83123 | 812135 / 596910 | 20.54 |
| cold | fast | 22 / 22 | 1471003 / 1033585 | 70850 / 69542 | 1289361 / 840388 | 17.57 |
| warm | fast | 22 / 22 | 305511 / 361296 | 0 / 0 | 300181 / 355925 | 65.99 |
| prose | turbo | 38 / 38 | 2163983 / 2130636 | 325113 / 321586 | 1602555 / 1140238 | 17.7 |
| code | turbo | 19 / 19 | 602551 / 827393 | 69324 / 71937 | 522577 / 715186 | 26.57 |
| cold | turbo | 22 / 22 | 777128 / 802145 | 54821 / 56989 | 590665 / 661779 | 27.86 |
| warm | turbo | 22 / 22 | 238329 / 262635 | 0 / 0 | 232317 / 251838 | 87.83 |

### Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M

| Case | Mode | Output tokens | Decode µs | Draft µs | Verify µs | tok/s |
|---|---|---:|---:|---:|---:|---:|
| prose | strict | 26 / 26 | 4406945 / 4338189 | 678285 / 601728 | 2110001 / 2169876 | 5.95 |
| code | strict | 28 / 28 | 2361795 / 2492196 | 340757 / 327488 | 1168800 / 1167162 | 11.54 |
| cold | strict | 27 / 27 | 2934752 / 3140222 | 197663 / 187740 | 1536064 / 1534781 | 8.89 |
| warm | strict | 27 / 27 | 814158 / 813235 | 0 / 0 | 667869 / 666537 | 33.18 |
| prose | fast | 26 / 26 | 4321739 / 4272305 | 603008 / 602902 | 2191433 / 2188897 | 6.05 |
| code | fast | 28 / 28 | 2249154 / 2236312 | 278959 / 278719 | 1060427 / 1063270 | 12.48 |
| cold | fast | 27 / 27 | 2124125 / 2254125 | 143848 / 140422 | 1108402 / 1167353 | 12.33 |
| warm | fast | 27 / 27 | 692740 / 692360 | 0 / 0 | 681096 / 680663 | 38.99 |
| prose | turbo | 26 / 26 | 4973708 / 4247535 | 628159 / 599553 | 2361210 / 2190235 | 5.64 |
| code | turbo | 28 / 28 | 1814622 / 2085433 | 233080 / 278926 | 900783 / 1060951 | 14.36 |
| cold | turbo | 27 / 27 | 2415921 / 3484195 | 138400 / 146052 | 1246589 / 1602515 | 9.15 |
| warm | turbo | 27 / 27 | 691415 / 692141 | 0 / 0 | 680059 / 681142 | 39.03 |

MiniCPM5 restored 43 cached tokens. Strict ran one 20-row WorkspaceSam verify and accepted 19/19 candidates. Fast and turbo verified 21 rows and accepted 20/20. There was no neural drafting on any warm arm. Fast spent an extra 40,484 and 98,571 µs in verification relative to the corresponding strict runs. Its zero relaxation setting makes ordinary copy verification use all 16 experts even when regular fast decoding uses 14 on interior layers. Turbo can use its own fixed router. The higher row count and different routing are observable. The timings alone cannot attribute the entire difference to either.

Nanbeige restored 69 tokens. The warm results were already ordered. Turbo lost on cold edits, including a live copy accepting only 8 of 15 proposals. Its default draft shortlist has 24,576 entries compared to 32,768 for fast.

## Supervised chat

Run `python3 tools/lab/m2/serve_smoke.py MODEL.gguf` with the Nanbeige model above. The temporary catalog launches the checkout server through `oxe serve` with 2048 context positions. Use the base alias and explicit strict mode header for strict text. Fast and turbo use their suffixed aliases. The companion draft was discovered locally.

| Check | Observation |
|---|---|
| Health and status | Both returned JSON |
| Two non-streaming turns | Second turn reused 50 prompt tokens |
| Fast and turbo followed by strict SSE | Both mode calls completed, strict text matched initial response through the SSE terminator |
| JSON schema | Parsed one required integer field with value 42 |
| Client closed an unfinished count | Slot observed idle 259 ms after close, subsequent strict response matched |
| Slots and metrics | One idle strict slot and zero active slots in Prometheus text |

The successful run completed eight chat calls including the intentional disconnect, with no unexpected errors or hangs. The repeated strict text digest was `73475cb40a568e8da8a045ced110137e159f890ac4da883b6b17dc651b3a8049`. Earlier setup runs encountered an invalid catalog budget, an unknown strict suffix, a startup 503 and a metrics format error. The latter revealed that the actual HTTP metrics route returns Prometheus text. The isolated benchmark reads shadow counters from status. The supervisor reads only an already ready child, with a bounded response and timeout.

A clean-cache `oxe tune MODEL.gguf` on MiniCPM5 selected three decode cores, four prefill cores, verify width 16, Q4_K Forge off. No exact four-row GEMM team passed. Placement used four-lane GEMV and finite bitwise comparisons to individual GEMVs. The 0-ULP witness applies to the accepted proxy and verify trials. It does not validate GEMM or establish optimal end-to-end placement.

## Vulkan qualification

Run `cargo test --release --locked -p oxe-gpu --features jit,hyperdrive --lib` with `fitq_model_shapes` or `fitq_projection_abba`, then `-- --ignored --nocapture`, with `OXE_FORBID_FALLBACK=1`. Both shape sweeps matched ARM64 SDOT in 81,460,736 of 81,460,736 FP32 outputs across 320 direct dispatches. The qualification plan explicitly permits all test widths. Ordinary scaled M2 Fq3p5 submissions reject unqualified shapes before mapping the input. They cannot silently reinterpret the weights as packed Q6_K. Raw verification remains available.

The isolated projection uses synthetic K=2048, N=16384, one warm-up and 32 synchronous calls per arm. A is packed Q6_K format 103. B is Fq3p5 with prepared A8 activations. A includes input lookup and output allocation. Ratios divide summed A times by summed B times. The encodings differ. Parity compares Fq3p5 GPU to Fq3p5 SDOT only.

| Trial | M | A1 µs | B1 µs | B2 µs | A2 µs | A/B |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1019.03 | 851.68 | 804.64 | 857.85 | 1.1332 |
| 1 | 4 | 1191.17 | 1067.19 | 1089.83 | 1185.03 | 1.1016 |
| 1 | 8 | 1432.03 | 1527.65 | 1539.50 | 1440.17 | 0.9364 |
| 1 | 16 | 1753.60 | 2295.20 | 2502.01 | 1713.47 | 0.7227 |
| 2 | 1 | 1000.89 | 844.30 | 798.68 | 844.23 | 1.1230 |
| 2 | 4 | 1078.29 | 1091.35 | 1087.48 | 1101.50 | 1.0004 |
| 2 | 8 | 1416.42 | 1494.88 | 1533.89 | 1399.64 | 0.9298 |
| 2 | 16 | 1755.68 | 2500.31 | 2495.03 | 1748.98 | 0.7016 |

M=4 was effectively tied in the repeat. M=1 and 4 qualify for this single shape. M=8 and 16 missed parity on time. A 64-thread workgroup experiment during compilation took 2048 and 2104 µs at M=8 versus 1469 and 1411 µs with 128 threads under load. That experiment was discarded. It cannot isolate occupancy or spills. The Year 4 shared-device stack remains available for qualification. Its historical M=8 result covers a different collection of projections. No end-to-end Fq3p5 model was substituted for either CPU chat model.

## Matched follow-up trials

For MiniCPM5 add `OXE_M2_REPLAY_K14=1` and `--arms strict fast fast strict`. The switch is off by default. It applies only to short fully cached greedy DSpark fast requests with a fixed 14-expert router. It retains full edge layers, winner comparisons and the existing taint boundary. Fast output can change. The per-dispatch router decision does not carry over to strict calls. On the eight strict responses all text hashes matched the initial plain arm.

| Case | Mode | Output tokens | Decode µs | Draft µs | Verify µs | tok/s |
|---|---|---:|---:|---:|---:|---:|
| prose | strict | 33 / 33 | 2939549 / 1787453 | 314047 / 97655 | 2118622 / 485770 | 13.96 |
| code | strict | 19 / 19 | 1011293 / 728844 | 129764 / 83659 | 752578 / 529206 | 21.84 |
| cold | strict | 22 / 22 | 1139418 / 1143720 | 85949 / 70296 | 948148 / 809120 | 19.27 |
| warm | strict | 22 / 22 | 304634 / 297212 | 0 / 0 | 263156 / 254733 | 73.11 |
| prose | fast | 34 / 34 | 2408529 / 2058970 | 268094 / 282583 | 531248 / 1619282 | 15.22 |
| code | fast | 19 / 19 | 1334827 / 806300 | 55134 / 69423 | 931569 / 695712 | 17.75 |
| cold | fast | 22 / 22 | 1165092 / 806911 | 70812 / 69825 | 1002642 / 577176 | 22.31 |
| warm | fast | 22 / 22 | 327261 / 270542 | 0 / 0 | 320327 / 264475 | 73.6 |

Warm fast edged ahead on aggregate but the first fast arm was slower. Both fast outputs matched the plain edit. Code inverted in the repeat. These are short, thermally variable trials. The improvement cannot be isolated from run variance.

For Nanbeige run `--arms fast turbo turbo fast`. This trial widened the default M2 turbo draft shortlist to 32,768. The target was unchanged.

| Case | Mode | Output tokens | Decode µs | Draft µs | Verify µs | tok/s |
|---|---|---:|---:|---:|---:|---:|
| prose | fast | 26 / 26 | 4006475 / 4234348 | 680429 / 599556 | 2183099 / 2192427 | 6.31 |
| code | fast | 28 / 28 | 1885886 / 2224037 | 242608 / 278723 | 901679 / 1060291 | 13.63 |
| cold | fast | 27 / 27 | 2061655 / 2096223 | 149846 / 140622 | 1109069 / 1107192 | 12.99 |
| warm | fast | 27 / 27 | 717728 / 691051 | 0 / 0 | 706083 / 679938 | 38.33 |
| prose | turbo | 26 / 26 | 4377053 / 4249676 | 662640 / 599860 | 2201797 / 2190653 | 6.03 |
| code | turbo | 28 / 28 | 2267873 / 2308867 | 293998 / 325353 | 1085243 / 1104894 | 12.24 |
| cold | turbo | 27 / 27 | 2524432 / 2453901 | 147417 / 138356 | 1249947 / 1238445 | 10.85 |
| warm | turbo | 27 / 27 | 691011 / 692593 | 0 / 0 | 679766 / 680757 | 39.03 |

The wider Nanbeige draft recovered some cold-edit throughput yet still trailed fast. Code also slowed. Commit `f3a092af123a998e82e060b7030cf3d4257f838b` restores the earlier Nanbeige settings and moves a replay guard test before the synthetic store is activated. These changes leave MiniCPM5 executable behavior unchanged. All 40 follow-up snapshots had zero swap. Zero inversions remains open.

## Two inventory passes in one server

Use MiniCPM5 with `--sweep --arms strict --prefill-e 4` and PI target 75 °C. Requested sizes run from 128 to 4096. The table shows actual prompt counts after fitting whole inventory records and applying the template. The maximum here is 4082. The sustained test below exceeds 4096. No cache hits, two output tokens and one response digest across the sweep. Memory is sampled after each response. The temperature sampler reads the hottest zone every 250 ms.

| Test | Request | Tokens | Prefill tok/s | Peak °C | RSS bytes | Anonymous bytes | Swap bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| sweep | 1 | 158 | 66.85 | 72.281 | 8781905920 | 706019328 | 0 |
| sweep | 2 | 542 | 90.71 | 79.982 | 9179021312 | 772849664 | 0 |
| sweep | 3 | 1046 | 66.04 | 81.669 | 9288941568 | 801882112 | 0 |
| sweep | 4 | 2054 | 54.87 | 81.849 | 9414344704 | 860717056 | 0 |
| sweep | 5 | 4082 | 39.54 | 82.023 | 9497575424 | 889323520 | 0 |
| sweep | 6 | 158 | 86.46 | 77.631 | 9564372992 | 889323520 | 0 |
| sweep | 7 | 542 | 90.27 | 80.183 | 9566420992 | 889323520 | 0 |
| sweep | 8 | 1046 | 58.45 | 81.875 | 9530900480 | 889339904 | 0 |
| sweep | 9 | 2054 | 62.53 | 82.338 | 9537814528 | 891092992 | 0 |
| sweep | 10 | 4082 | 40.22 | 82.701 | 9473179648 | 891174912 | 0 |

Second-pass total RSS ranged from 9,473,179,648 to 9,566,420,992 bytes. The second endpoint fell 24,395,776 bytes from the first, while anonymous memory rose 1,851,392 bytes. This is a CPU server residency check. Constant RSS and end-to-end Fq3p5 residency are unproven.

## Long prefill with team control

Use `--sustained --arms strict --prefill-e 4` with the same MiniCPM5 target and draft. Decode stays on 4P. Each process primes once then handles two uncached prompts of 4,130 tokens and two generated tokens each. No cooldown between prompts. The PI setpoint applies to the die sensor between chunks. The peak is the highest sampled zone. Reactive uses auto pacing without a PI target. These sequential runs are not a mirrored thermal ABBA or a long decode stress test.

On the explicit performance-first M2 topology the middle pool is created once for PI. At target minus one degree the controller steps down to 4P+2E and at target it steps down to 4P. Each change resets the integral. Delays start only on a subsequent hot sample at the smallest team. Recovery uses two degrees of hysteresis. The controller keeps prompt boundaries unchanged. The 75 °C runs recorded respectively 6 and 8 samples with four busy efficiency cores and 10 each with two. The sampler counts CPUs with at least 100 ms of thread time per interval. Zero active efficiency cores can include idle intervals.

| Control | Request | Tokens | Prefill tok/s | Peak °C | RSS bytes | Anonymous bytes | Swap bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| reactive | 1 | 4130 | 40.31 | 78.185 | 9378332672 | 857391104 | 0 |
| reactive | 2 | 4130 | 44.41 | 79.243 | 9391849472 | 857899008 | 0 |
| PI 75 | 1 | 4130 | 38.72 | 81.463 | 9351184384 | 882425856 | 0 |
| PI 75 | 2 | 4130 | 41.72 | 80.113 | 9418735616 | 885719040 | 0 |
| PI 70 | 1 | 4130 | 36.55 | 77.257 | 9561604096 | 877936640 | 0 |
| PI 70 | 2 | 4130 | 37.23 | 80.015 | 9503588352 | 878444544 | 0 |
| PI 67 | 1 | 4130 | 32.16 | 74.732 | 9462628352 | 865288192 | 0 |
| PI 67 | 2 | 4130 | 37.38 | 79.322 | 9491808256 | 865796096 | 0 |

Total prompt tokens divided by summed prompt seconds gives 42.26 tok/s reactive, 40.16 with PI 75, 36.88 with PI 70 and 34.58 with PI 67. PI 75 lost 5.0% and ran hotter. PI 67 missed the ceiling by 0.322 °C on its second request. At the lowest setpoint the sampler saw no sustained four-efficiency-core interval after priming. The fastest team may already be above the first threshold before the next chunk. No tested setting met both objectives. The existing setpoint is a feedback target and cannot cap within-chunk peaks.

All 18 inventory completions across the four sustained trials and two variable-length passes had response text SHA-256 `d1068beeb96a6a79937661d5cc9f290dddaa5730e64b7ab2b238078a1194c614`. VmSwap was zero for all 133 measured snapshots including primes. This does not establish swap behavior on hosts with swap enabled.

## Checks

Rust 1.100.1 passed workspace formatting, locked all-target Clippy with warnings denied, both environment documentation tests and 25 startup tests. Four thermal tests, the fixed-router replay test, the Nanbeige draft configuration test, two tuning tests and two M2 GPU policy tests passed. The tree scanner found no secrets or SDK material. No release or default performance claims follow from these trials.
