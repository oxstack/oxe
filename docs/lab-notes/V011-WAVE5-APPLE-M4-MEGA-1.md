# Wave 5 measurements on Apple M4 Pro

Development tests on macOS with 48 GiB of unified memory, based on
`86ba8d4d`. These are local engine and synthetic graph measurements.
They exclude HTTP, tokenization, and prompt time unless stated otherwise.
All Rust release builds used `CARGO_INCREMENTAL=0`,
`CARGO_PROFILE_RELEASE_LTO=off`, `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`
and disabled debug info. The model directories were write-protected.
Each ABBA row gives both samples of each arm in time order. For fixed
64-step cases the rate is 64 divided by the mean elapsed seconds.
Small differences on these short runs may be noise.

The only new default is MiniCPM5 relaxed Metal routing on Apple M4 Pro.
The fresh-process comparison measured +11.3–13.3% fast and +15.8–19.6%
turbo. Set `OXE_MINI_METAL_PRUNE=off` for full routing. Qwen4 fixed K
remains opt-in. No image or scheduler changes ship.

## MiniCPM5 15B A2.5B Q4_K_M

The previous 94 tok/s measured single-token calls after restoring a
512-token anchor. No suffix lookup, DSpark, workspace retrieval or
multi-token verification ran in that loop. The server's wide-copy
preference also requires zero relaxation. The model's CPU `pruned_copy`
does not select Metal kernels. The Metal backend already accepts 16 rows.

The `mini_decode "$MINI" --copy-abba` experiment seeds a suffix automaton
with the restored prompt and its strict suffix. A verifies one token at
a time. B probes a match of at least six tokens (four for turbo), requires
four available proposals and verifies at most 15 plus the pending token.
Only the matching prefix commits. The comparison includes lookup,
verification and SAM updates. It excludes anchor restore and SAM creation.
This isolates copy economics without a neural draft or a server scheduler.

With the original relaxed matrix projection, the fast M=16 run changed a
subsequent identifier from `offset_15` to `offset_13`. Copy verification
now uses the same projection order as M=1 while retaining the requested
routing width. The comparison checks both the 64 winners and serialized
state for *every* arm. Replay switches back to strict after turbo, reloads
the original strict anchor and requires the same IDs and state as the
initial strict run. All measured Metal allocation deltas were zero.

| Workload | A1 ms | B1 ms | B2 ms | A2 ms | A tok/s | B tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| warm strict | 803.83 | 753.32 | 756.28 | 781.63 | 80.7 | 84.8 | +5.0% |
| warm fast | 700.78 | 638.17 | 642.78 | 719.51 | 90.1 | 99.9 | +10.9% |
| warm turbo | 659.51 | 652.99 | 664.52 | 686.75 | 95.1 | 97.2 | +2.2% |
| warm replay | 800.51 | 733.57 | 735.56 | 790.22 | 80.5 | 87.1 | +8.3% |
| copy strict | 797.48 | 270.22 | 270.01 | 802.18 | 80.0 | 236.9 | +196.1% |
| copy fast | 716.00 | 231.13 | 230.28 | 716.08 | 89.4 | 277.4 | +210.4% |
| copy turbo | 681.73 | 217.37 | 216.47 | 683.45 | 93.8 | 295.0 | +214.7% |
| copy replay | 802.53 | 270.51 | 269.73 | 802.62 | 79.7 | 236.9 | +197.1% |

The rewrite accepted 8 of 15 strict proposals, 21 of 55 fast and 10 of
30 turbo. Turbo still required 54 calls. Verbatim copying accepted 60 of
60 proposals in four full bursts. The 295 tok/s figure applies only to
that continuation. The rewrite reached 97.2 tok/s. No cross-device speed
ratio follows from these workloads.

### Single-token router controls

A uses strict mode. B uses the indicated relaxed preset with the router
explicitly enabled, K=10 or K=8, on layers 3 through 25. The original
single-token driver ran during compilation. The tool prompt was a
separate ABBA. Both time 64 decode calls after the prompt winner,
continuing through stop markers for a fixed workload.

| Workload | A1 ms | B1 ms | B2 ms | A2 ms | A tok/s | B tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose fast | 729.55 | 641.76 | 640.47 | 737.71 | 87.2 | 99.8 | +14.4% |
| prose turbo | 740.77 | 614.74 | 620.08 | 735.62 | 86.7 | 103.7 | +19.6% |
| rust fast | 733.33 | 643.67 | 647.90 | 742.09 | 86.8 | 99.1 | +14.2% |
| rust turbo | 734.91 | 616.37 | 616.35 | 736.34 | 87.0 | 103.8 | +19.3% |
| cold fast | 765.63 | 680.67 | 681.19 | 768.50 | 83.4 | 94.0 | +12.6% |
| cold turbo | 774.31 | 649.07 | 650.09 | 766.79 | 83.1 | 98.5 | +18.6% |
| warm fast | 773.13 | 700.07 | 697.28 | 767.99 | 83.1 | 91.6 | +10.3% |
| warm turbo | 770.02 | 735.23 | 663.49 | 771.18 | 83.1 | 91.5 | +10.2% |
| json fast | 737.28 | 646.58 | 652.02 | 742.53 | 86.5 | 98.6 | +14.0% |
| json turbo | 774.27 | 630.80 | 613.68 | 735.12 | 84.8 | 102.9 | +21.3% |
| tool fast | 771.23 | 648.51 | 642.69 | 728.56 | 85.3 | 99.1 | +16.2% |
| tool turbo | 728.10 | 614.36 | 610.83 | 727.96 | 87.9 | 104.5 | +18.8% |

The supplied JSON prefix was `{"name":"add","arguments":`. All eight
completions through the first end marker parsed to
`{"name":"add","arguments":{"a":17,"b":25}}`. Turbo prose continued
“a man stood on the shore, his hands clasped behind his back. He watched
the boat until it disappeared”. Turbo completed the supplied Rust body
with the following code.

```rust
let mut seen = std::collections::HashSet::new();
for (i, &v) in values.iter().enumerate() {
    if seen.contains(&v) {
        return Some(i);
    }
    seen.insert(v);
}
None
```

The two generated MiniCPM5 Rust bodies compiled and passed checks on an empty
slice, a distinct pair and a three-element slice with a duplicate.

### Pruning switch in fresh processes

Here A disables pruning with `OXE_MINI_METAL_PRUNE=off`. B leaves the
switch unset on Apple M4 Pro. Each arm runs both relaxed presets with
the same 64-call budget and strict prefill. This comparison isolates
the switch within a preset.

| Workload | A1 ms | B1 ms | B2 ms | A2 ms | A tok/s | B tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| tool fast | 752.93 | 679.23 | 672.66 | 775.05 | 83.8 | 94.7 | +13.0% |
| tool turbo | 766.56 | 649.85 | 649.82 | 761.21 | 83.8 | 98.5 | +17.6% |
| prose fast | 761.78 | 677.50 | 678.55 | 769.23 | 83.6 | 94.4 | +12.9% |
| prose turbo | 756.60 | 648.26 | 648.25 | 760.24 | 84.4 | 98.7 | +17.0% |
| rust fast | 769.21 | 677.84 | 663.79 | 749.36 | 84.3 | 95.4 | +13.2% |
| rust turbo | 769.46 | 641.73 | 646.29 | 770.81 | 83.1 | 99.4 | +19.6% |
| cold fast | 799.46 | 715.24 | 714.14 | 801.72 | 79.9 | 89.5 | +12.0% |
| cold turbo | 802.58 | 686.20 | 686.29 | 786.96 | 80.5 | 93.3 | +15.8% |
| warm fast | 802.19 | 714.44 | 716.74 | 790.47 | 80.4 | 89.4 | +11.3% |
| warm turbo | 802.41 | 686.63 | 669.73 | 784.69 | 80.7 | 94.4 | +17.0% |
| json fast | 751.74 | 675.66 | 659.80 | 761.67 | 84.6 | 95.8 | +13.3% |
| json turbo | 764.44 | 645.19 | 648.57 | 764.90 | 83.7 | 98.9 | +18.2% |

The fixed-token sweep over widths 1–16 reported 124/136 strict winners
and worst KL 0.010245 with pruning disabled for each relaxed preset.
With the default it reported 90/136 and 0.180289 for fast and 66/136
and 0.518333 for turbo. This deliberately repetitive probe counts each
lane at every width. The result shows material drift despite coherent
short samples. Strict still uses 16 experts. The narrower routing
applies only to a relaxed single sequence on the selected device.
Explicit `off` keeps all 16 routes. Packed slots stay full width.

### Strict replay and chained execution

For seeds 1462, 2193, 2924, 3655 and 4386, each width from 1 through 16
replayed 320/320 plain winners, bitwise finite full logits and serialized
KV. The little-endian winner SHA-256 was
`95e628664c4b03bec600561d230c2013b8975d49b89d38ba69d32a6062c93381`.

A separate diagnostic built from the base Metal encoder bound each GPU
winner to the next embedding. It retained all 64 full logit rows and
cleared the KV backing before each arm. Each row's CPU argmax matched
its GPU record. All 130560 finite FP32 values per tick and the entire
KV backing matched the first A arm byte for byte. All 20 runs had zero
Metal allocation growth after allocating diagnostic storage. The winner
digest matched the width replay. The first sample includes a cold start.

| Seed | One A1 ms | Eight B1 ms | Eight B2 ms | One A2 ms |
|---|---:|---:|---:|---:|
| 1462 | 824.91 | 720.22 | 718.95 | 727.65 |
| 2193 | 726.47 | 718.75 | 725.57 | 742.68 |
| 2924 | 728.13 | 717.84 | 717.49 | 725.73 |
| 3655 | 728.54 | 725.04 | 719.66 | 729.20 |
| 4386 | 725.42 | 719.52 | 718.72 | 747.75 |

Including the cold arm gives a 2.76% time reduction. This is an isolated
command-buffer test. Shipping an eight-token scheduler still requires
handling early stops, stream callbacks, cancellation and partial commits.

## Qwen4 35B A3B UD-Q4_K_S

The existing Metal router already supports relative cutoffs and a second
singleton pass. The trial replaces these with fixed widths of six or four
on eligible layers 3–37. It multiplies surviving weights by the square
root of the original sum of squares divided by the retained sum of
squares. Strict, protected copies, packed chats and prompt passes remain
outside the experiment. Both arms used all 256 resident experts per layer.

The first sweep overlapped compilation. A uses the existing policy, B
selects fixed K. Within each process, each case runs strict then fast
then turbo, restoring the strict prompt before each. Both cold and warm
edits have 730 input tokens. The latter reuses a 512-token snapshot.
The 4K case decodes after exactly 4096 prompt tokens. Timing covers 64
single-token full-logit calls. Strict is an unchanged control in A and B.

| Workload | A1 ms | B1 ms | B2 ms | A2 ms | A tok/s | B tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose strict | 1220.79 | 1319.71 | 1211.31 | 1203.14 | 52.8 | 50.6 | -4.2% |
| Prose fast | 1152.33 | 1216.03 | 1120.54 | 1158.06 | 55.4 | 54.8 | -1.1% |
| Prose turbo | 1191.55 | 1251.36 | 1072.69 | 1152.19 | 54.6 | 55.1 | +0.8% |
| Rust strict | 1212.19 | 1378.26 | 1176.05 | 1161.07 | 53.9 | 50.1 | -7.1% |
| Rust fast | 1159.04 | 1272.13 | 1123.09 | 1160.10 | 55.2 | 53.4 | -3.2% |
| Rust turbo | 1161.71 | 1204.80 | 1111.67 | 1257.32 | 52.9 | 55.3 | +4.4% |
| Cold edit strict | 1196.28 | 1253.29 | 1254.90 | 1304.31 | 51.2 | 51.0 | -0.3% |
| Cold edit fast | 1170.15 | 1222.33 | 1179.68 | 1208.28 | 53.8 | 53.3 | -1.0% |
| Cold edit turbo | 1180.62 | 1205.39 | 1091.22 | 1222.36 | 53.3 | 55.7 | +4.6% |
| Warm edit strict | 1467.63 | 1495.51 | 1560.84 | 1686.71 | 40.6 | 41.9 | +3.2% |
| Warm edit fast | 1216.60 | 1299.72 | 1264.72 | 1242.80 | 52.0 | 49.9 | -4.1% |
| Warm edit turbo | 1228.37 | 1197.50 | 1236.34 | 1264.24 | 51.4 | 52.6 | +2.4% |
| 4K strict | 1374.63 | 1380.38 | 1454.85 | 1361.59 | 46.8 | 45.1 | -3.5% |
| 4K fast | 1335.30 | 1291.10 | 1286.49 | 1330.10 | 48.0 | 49.7 | +3.4% |
| 4K turbo | 1334.52 | 1252.51 | 1297.32 | 1310.89 | 48.4 | 50.2 | +3.7% |
| Tool strict | 1176.22 | 1222.69 | 1358.50 | 1175.72 | 54.4 | 49.6 | -8.9% |
| Tool fast | 1157.18 | 1147.42 | 1161.56 | 1177.26 | 54.8 | 55.4 | +1.1% |
| Tool turbo | 1149.95 | 1070.13 | 1111.67 | 1170.41 | 55.2 | 58.7 | +6.4% |

Mean KL(strict || preset) in nats, evaluated on the same first 16
strict inputs for each prompt using every vocabulary entry, FP64
log-sum-exp and FP64 summation. A and B each reproduced their own
free-running samples. The strict outputs agreed across arms.

| Case | Fast A | Fast B | Turbo A | Turbo B |
|---|---:|---:|---:|---:|
| 0 | 0.00000000 | 0.03108726 | 0.00000000 | 0.09478172 |
| 1 | 0.00000000 | 0.00633552 | 0.00042084 | 0.01896973 |
| 2 | 0.00000000 | 0.00277063 | 0.00001270 | 0.00905465 |
| 3 | 0.00000000 | 0.00319862 | 0.00000314 | 0.00828011 |
| 4 | 0.00000000 | 0.00000087 | 0.00000001 | 0.00000096 |
| 5 | 0.00000000 | 0.04388223 | 0.00051244 | 0.05135525 |

Case numbers denote prose, Rust, cold edit, warm edit, 4K and tool,
respectively. In the first sweep, all 24 first JSON objects parsed with the requested
arguments. Unconstrained generation continued with extra text, so the
full responses fail a JSON-only contract. Fixed K turbo continued
“a man stood on the dock, staring into the water. He was waiting for
something—or someone.” The Rust probe exposes a stronger limitation.
Strict generated `seen[x]` for a `u32`. Turbo used `seen[x as usize]`
on a vector of length `xs.len()`, which can panic. Fast returned a
duplicate for an out-of-range value. No arm qualifies as fully correct
code generation.


### Follow-up after the main builds

Same router experiment and prompts in fresh processes, without
concurrent Cargo builds. The KL table was unchanged to the precision
shown. Strict used identical computation with the switch on and off.

| Workload | A1 ms | B1 ms | B2 ms | A2 ms | A tok/s | B tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose strict | 1235.95 | 1269.01 | 1267.68 | 1273.70 | 51.0 | 50.5 | -1.1% |
| Prose fast | 1305.92 | 1218.25 | 1211.33 | 1224.98 | 50.6 | 52.7 | +4.2% |
| Prose turbo | 1258.26 | 1169.96 | 1146.86 | 1235.55 | 51.3 | 55.2 | +7.6% |
| Rust strict | 1221.05 | 1228.73 | 1194.86 | 1221.50 | 52.4 | 52.8 | +0.8% |
| Rust fast | 1231.39 | 1180.90 | 1206.25 | 1219.07 | 52.2 | 53.6 | +2.7% |
| Rust turbo | 1230.48 | 1165.86 | 1161.81 | 1218.13 | 52.3 | 55.0 | +5.2% |
| Cold edit strict | 1253.36 | 1236.37 | 1209.88 | 1233.06 | 51.5 | 52.3 | +1.6% |
| Cold edit fast | 1252.62 | 1161.86 | 1204.73 | 1238.25 | 51.4 | 54.1 | +5.3% |
| Cold edit turbo | 1250.86 | 1144.84 | 1138.13 | 1251.42 | 51.2 | 56.1 | +9.6% |
| Warm edit strict | 1272.06 | 1207.72 | 1246.14 | 1225.66 | 51.2 | 52.2 | +1.8% |
| Warm edit fast | 1247.81 | 1217.81 | 1204.98 | 1248.08 | 51.3 | 52.8 | +3.0% |
| Warm edit turbo | 1250.15 | 1165.53 | 1148.16 | 1214.58 | 51.9 | 55.3 | +6.5% |
| 4K strict | 1352.73 | 1356.54 | 1347.81 | 1340.85 | 47.5 | 47.3 | -0.4% |
| 4K fast | 1329.22 | 1314.66 | 1292.90 | 1308.84 | 48.5 | 49.1 | +1.2% |
| 4K turbo | 1338.87 | 1257.33 | 1261.87 | 1344.47 | 47.7 | 50.8 | +6.5% |
| Tool strict | 1222.96 | 1233.54 | 1186.96 | 1214.44 | 52.5 | 52.9 | +0.7% |
| Tool fast | 1198.38 | 1218.67 | 1147.41 | 1212.91 | 53.1 | 54.1 | +1.9% |
| Tool turbo | 1207.34 | 1153.34 | 1111.26 | 1236.86 | 52.4 | 56.5 | +7.9% |

The second sweep measured 1.2–5.3% higher fast throughput and 5.2–9.6%
higher turbo throughput. Strict varied between −1.1% and +1.8%. The
independent trials disagree on several fast results. The speedup falls
well short of 1.8×. Fixed K remains an explicit experiment, disabled by
default. The token locks govern speculative substitutions. They cannot
guarantee agreement between a pruned and a strict target.

### DFlash2 and the relaxed acceptance trial

Strict DFlash2 replay matched 320/320 plain tokens across the first five
prompts. The 64 additional speculative ticks had zero Metal allocation
growth. This checks token identity on the same backend. The Qwen4
test does not compare full serialized state across every tree width.

The budget diagnostic prices an unlocked substitution at
`gap * tanh(gap / 2)` nats. For unit-temperature softmax the KL of
exchanging winner and candidate probabilities is `(p - q) * gap`.
Conditioning on the pair gives an upper bound. This quantity excludes
changes from routing and later differences in history. The trial starts
with 0.25 nat and replenishes 0.02 per visited node up to that ceiling.
Exact child matches win first. Tier checks cover both sides before
charging the best relaxed sibling. Sampled acceptance is unchanged.

A and B both used fixed K with DFlash2. B added the bucket. Each arm
restored a strict prompt checkpoint, then ran until at least 64 new tokens,
counting whole final bursts. All four samples are tok/s. The initial
prose arm includes startup effects. Compilation overlapped portions of
this run. The budget lost throughput on turbo prose and warm edits, so
it remains test-only.

| Case | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 fast | 35.38 | 59.40 | 54.28 | 59.40 | 47.4 | 56.8 | +19.9% |
| 0 turbo | 70.34 | 60.77 | 64.65 | 63.71 | 67.0 | 62.7 | -6.4% |
| 1 fast | 88.98 | 88.05 | 95.03 | 95.23 | 92.1 | 91.5 | -0.6% |
| 1 turbo | 91.81 | 91.30 | 84.44 | 75.40 | 83.6 | 87.9 | +5.1% |
| 2 fast | 56.72 | 68.17 | 74.88 | 79.23 | 68.0 | 71.5 | +5.2% |
| 2 turbo | 80.82 | 81.69 | 77.42 | 78.30 | 79.6 | 79.6 | -0.0% |
| 3 fast | 73.20 | 75.81 | 73.60 | 75.23 | 74.2 | 74.7 | +0.7% |
| 3 turbo | 73.67 | 70.18 | 70.97 | 73.57 | 73.6 | 70.6 | -4.1% |
| 4 fast | 106.03 | 116.29 | 122.32 | 118.64 | 112.3 | 119.3 | +6.2% |
| 4 turbo | 116.85 | 116.61 | 118.06 | 119.83 | 118.3 | 117.3 | -0.8% |
| 5 fast | 88.77 | 81.46 | 79.51 | 76.28 | 82.5 | 80.5 | -2.5% |
| 5 turbo | 82.16 | 84.48 | 86.29 | 79.55 | 80.9 | 85.4 | +5.6% |

The rebuilt Metal API validation run checked finite logits, winners,
runner-up scores and candidate scores at each width. The indirect grids
reported these totals across all 40 layers. One row gives exactly
5 × 8 + 35 × K. Wider trees share experts between rows.

| Rows | Full | K=6 | K=4 |
|---:|---:|---:|---:|
| 1 | 320 | 250 | 180 |
| 4 | 552 | 438 | 318 |
| 8 | 714 | 555 | 415 |
| 16 | 893 | 693 | 517 |

The Metal API validation profile recorded 650–651 barriers at one row,
690–691 at four and 730–731 at eight or sixteen. Device timestamp
samples were invalid in that diagnostic. No barrier was removed.

## Resident image trials at 1024²

These fixtures use synthetic weights. All image results are development
probes. No trained-weight latency or perceptual quality claim follows.

The VAE B kernel unrolled the Winograd K loop twice and wrote adjacent
accumulator elements explicitly. Each process warmed once and compared
two measured decodes bit for bit with the warmup. All four processes
returned SHA-256
`091255b3b6cc511d298978bb8783d5fdc44bb6754fbb6d3a9f7e28674d77cc77`
with zero Metal allocation growth. The difference is below one millisecond
on the mean. Removed the trial.

| VAE wall ms | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| First | 1435.08 | 1420.66 | 1425.31 | 1413.55 |
| Second | 1420.92 | 1411.69 | 1426.81 | 1417.72 |

A diagnostic closed and waited on each dispatch. The full synthetic
Klein step (five double blocks and twenty single blocks) repeated in
7.3384 and 7.3397 s with zero Metal growth. Its strict SHA-256 was
`8ab1428440df660a32cd9aa872688b864c0f1df6e01a55db066c244c07b544f8`.
The final repeat's 251 GPU intervals, grouped in encoder order, included
5619.996 ms in 81 GEMMs and 1453.101 ms in 25 attention dispatches.
Embedding took 29.200 ms, residuals 19.835 ms, normalization 20.746 ms,
rotary embedding 26.990 ms and gates 44.346 ms. Diagnostic command
boundaries add overhead.

The VAE breakdown sums GPU intervals for the final measured cycle,
with the same diagnostic synchronization.

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `win_product` | 599 | 794.586 |
| `mid_flash` | 1 | 162.511 |
| `image_norm_stats` | 30 | 150.417 |
| `win_input` | 599 | 98.199 |
| `win_output` | 599 | 67.930 |
| `pointwise` | 5 | 59.517 |
| `image_norm_apply` | 30 | 31.791 |
| `image_branch` | 17 | 24.403 |
| `image_halo` | 1 | 9.163 |

### First-block drift and extrapolation

A separate five-step relaxed diagnostic measured first-block relative
L2 drift after each full step. The four comparisons were 0.887609,
0.898760, 0.980218 and 1.074463. None approached 0.09. To measure the
quality cost, a deliberately loose 1.5 threshold allowed steps three
and four to skip after the first block. Both used the last two full
residuals via `delta + 0.5 * (delta - prev_delta)`. The final step ran
in full. There were zero additional Metal bytes in either trajectory.

Full evaluation took 39.003 s versus 28.732 s for two skips. After
the same VAE, RGB PSNR was only 18.20 dB against the full relaxed run,
using the reference absolute peak and mean squared error. This single
screen failed the 26 dB minimum. No threshold change, extrapolator or
skip path was retained.

## Reproduction and limits

Set `MINI` to the MiniCPM5 Q4_K_M file. Set `OXE_MODEL_QWEN4` to the
first Qwen4 shard and `OXE_DFLASH2_MODEL` to its BF16 draft. Run on a
resident Metal system with warm expert storage, one process at a time.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_PROFILE_RELEASE_DEBUG=0
cargo build --locked --release -p oxe-metal --example mini_decode
export OXE_MINI_METAL_DECODE=on
mini=target/release/examples/mini_decode
"$mini" "$MINI" --strict-widths
"$mini" "$MINI" --copy-abba
"$mini" "$MINI" --route-abba
for arm in off default default off
do
    if test "$arm" = off
    then export OXE_MINI_METAL_PRUNE=off
    else unset OXE_MINI_METAL_PRUNE
    fi
    "$mini" "$MINI" --route-once
done
unset OXE_MINI_METAL_PRUNE
export OXE_METAL_QWEN_PREFILL=1 OXE_METAL_QWEN_STEP=1 OXE_PREWARM=1
for arm in off on on off
do
    OXE_METAL_QWEN_FIXED_K="$arm" cargo test --locked --release -p server --features flash --lib native_metal_route_quality -- --ignored --nocapture
done
export OXE_METAL_QWEN_FIXED_K=on
cargo test --locked --release -p server --features flash --lib native_metal_dflash2 -- --ignored --nocapture --test-threads=1
MTL_DEBUG_LAYER=1 OXE_METAL_STEP_PROFILE=1 cargo test --locked --release -p server --features flash --lib native_metal_relaxed_tree_scores -- --ignored --nocapture
```

The chaining, image profiling and rejected image kernels were temporary
instrumentation. The committed drivers cover language routing, full
width replay, copy bursts and the test-only budget. The strict prompt
backend, persisted formats, speculation defaults and server scheduler
are unchanged. Engine replay and the separate server cache tests cover
different boundaries. These runs do not establish universal coherence,
an end-to-end HTTP edit rate, or exactness across different backends.

Workspace formatting and both environment documentation tests passed.
The tracked-tree scan found no SDK material or secrets. Targeted release
Clippy completed with warnings in unchanged code. Unit checks passed
for 37 server cases including cache taint, startup switches, token locks
and the budget, three model cases, seven GPU cases and three Metal cases.
Four additional physical image checks passed under Metal API validation.
The full workspace suite was not run.
