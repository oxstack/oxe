# V011-SUPERNOVA-1 on Apple M4 Pro

The baseline is [00cbddd2](https://github.com/oxstack/oxe/commit/00cbddd2ae3eb2150543014cb964c9e5ba19b76c). These are development measurements with Rust 1.99.0. No hardware DRAM counters were collected. Release builds disabled incremental compilation and LTO and used eight codegen units.

## MiniCPM5-15B-A2.5B Q4_K_M

The stock Metal replay driver passed all 16 widths against single-row execution, including finite bitwise logits, hidden taps and serialized KV. The tree, restore, copy, partial commit and resident continuation checks passed. Width eight reported zero Metal allocation growth over 64 verify ticks after warmup. The short-context verify time was 38.112 ms during compilation.

The standalone uniform panel probe at 128 threads measured 0.409438, 0.706094 and 2.159688 ms for Q4_K gate/up at widths 1, 4 and 8. Q6_K down took 0.394250 and 0.965396 ms at widths 4 and 8. All widths replayed against width one. These synthetic panels have no routing or combine. Their effective GB/s counts one packed read per expert.

For the 4,096-token measurements, each arm starts a new process with the same packed weights and FP16 KV, capacity 4,352. Run the release mini_decode example with the target GGUF and `--profile-widths`, setting `OXE_METAL_RESIDENT_PROFILE=wall`. Each cell is the median command-buffer GPU time in ms for eight repeated verifies after one warmup at that width. The driver checks repeated winners within each arm. The prefill logits digest is separate from decode parity.

### Shared KV across eight query heads

Each threadgroup now reads one key vector for two sets of four query heads and reuses each value across both. A row launches four groups per interval instead of eight. This halves the logical K/V traversals while keeping 256-key boundaries, FP32 reduction order, tree suffix addressing and the merge layout. Changing to 128 keys would change the reduction tree. The partial buffer size is unchanged.

| Verify rows | A first | B first | B second | A last | Mean time saved |
|---:|---:|---:|---:|---:|---:|
| 1 | 13.0500 | 12.9980 | 12.9719 | 13.0366 | 0.45% |
| 5 | 33.5279 | 32.7509 | 32.7387 | 33.5555 | 2.38% |
| 6 | 39.1930 | 38.4151 | 38.3640 | 39.1965 | 2.05% |
| 7 | 43.3822 | 42.1012 | 42.0703 | 43.4332 | 3.05% |
| 8 | 48.0363 | 46.0053 | 46.1179 | 48.0813 | 4.16% |

At eight rows the mean fell from 48.0588 to 46.0616 ms. The 20–26 ms goal remains open. The prefill digest matched across these runs. Compilation overlapped portions of the sweep. The small width-one difference is insufficient evidence of a speedup.

### Final MiniCPM5 checks

The eight-head build passed 16/16 bitwise widths, tree verification, restore, copy, partial commit and prefix continuation. The driver reported zero allocation growth for both verify and multi-slot decode at widths 1, 2, 4, 8 and 16. Its width-eight verify loop ran 64 ticks after a warmup. This counter measures the difference between endpoints.

The final server ran with 4,608 context, eight workers, temperature zero, repeat penalty one and 64 output IDs per request. Each fresh plain and DSpark depth-five process used the same workload order. The trace confirmed resident Metal decode and DSpark. Direct array comparisons matched 320/320 IDs. The warm edit extended the cold prompt by three tokens.

| Strict workload | Prompt tokens including cache | Cached tokens | Matching IDs |
|---|---:|---:|---:|
| Prose | 12 | 0 | 64 |
| Code | 18 | 0 | 64 |
| Cold edit | 1,050 | 0 | 64 |
| Warm edit | 1,053 | 1,050 | 64 |
| Long prefill | 4,096 | 0 | 64 |

### Rejected alternatives

The following cells show A, B, B, A GPU times in ms in execution order. A uses the original kernel. Each experiment changes one scheduling decision. Adjacent blocks share a baseline arm where applicable.

| Change | Rows | A first | B first | B second | A last |
|---|---:|---:|---:|---:|---:|
| Eight-wide expert panels | 1 | 13.0309 | 13.0872 | 13.0376 | 13.1878 |
| Eight-wide expert panels | 5 | 33.5323 | 35.3279 | 35.3132 | 33.8366 |
| Eight-wide expert panels | 6 | 39.1287 | 41.6102 | 41.5896 | 39.1076 |
| Eight-wide expert panels | 7 | 43.3778 | 46.2639 | 46.1765 | 43.4489 |
| Eight-wide expert panels | 8 | 48.0698 | 51.2376 | 51.0212 | 47.9669 |
| Shared gate/up in panels of eight | 1 | 13.0718 | 13.2659 | 13.3745 | 14.0170 |
| Shared gate/up in panels of eight | 5 | 33.6171 | 34.3200 | 34.3997 | 35.1873 |
| Shared gate/up in panels of eight | 6 | 39.1122 | 39.6455 | 39.6536 | 40.5850 |
| Shared gate/up in panels of eight | 7 | 43.3796 | 43.9528 | 44.0209 | 45.0146 |
| Shared gate/up in panels of eight | 8 | 48.4952 | 48.1907 | 48.3670 | 49.6300 |
| 64-thread dense projections | 1 | 13.0366 | 13.2003 | 13.1002 | 13.0347 |
| 64-thread dense projections | 5 | 33.5555 | 33.5770 | 33.6651 | 33.5476 |
| 64-thread dense projections | 6 | 39.1965 | 38.9867 | 39.2849 | 39.1508 |
| 64-thread dense projections | 7 | 43.4332 | 43.3392 | 43.4387 | 43.4195 |
| 64-thread dense projections | 8 | 48.0813 | 48.1195 | 48.1729 | 48.0693 |

Eight-wide expert panels regressed every wide case. The shared gate/up variant flattened the router grid and passed contiguous shared slots to a multi-row dot. It lost the first leg at widths five through seven and the closing control drifted. The first attempt overlapped Qwen4 on the opening control and was repeated in full. That discarded run measured 48.9285, 48.6304, 48.3931 and 48.0363 ms at width eight, with the opening width-five control at 112.8734 ms. Smaller projection threadgroups showed no consistent gain.

## Qwen4 Metal tests

The original step test failed at the route-index assertion on the first run. It counted every synthetic pick but left its weight unspecified. The shader skips zero-weight picks. The updated fixture explicitly sets live weights to one and appends one zero-weight pick that would overwrite the first route of expert 255 if processed. It checks both the untouched rank and the complete route map across 15 indirect grids.

The full-head step suite passed all four configurations, including Q6_K screening at vocabulary 248,320, 18 grouped Q6_K widths, 25 recurrent replay widths and eight sparse attention contexts. The window suite passed widths 1–25 with `OXF_GGML_PROD=vendor/ggml-flash/generated/upstream`. These are kernel tests.

The real-weight server test `native_metal_window_rejection_replays_full_logits` passed at widths 2–25 with context 512 and a 154-token prefix. All vocabulary entries were finite and equal to the sequential reference. Rewind and direct partial commit produced matching recurrent state and bitwise replay logits. The native Metal prompt versus plain and quiet replay test and the relaxed tree score test also passed. These checks cover the retained runtime. No separate 64-tick Qwen4 allocation trace was collected.

### Single-pass Q6_K head

A temporary version of the grouped test used 248,320 synthetic outputs by 2,048 inputs and compared two four-row tiles with one padded eight-row tile. Each arm reports the median GPU time of nine dispatches after two warmups. Every live output matched bitwise and the guard row was untouched.

| Rows | A first ms | B first ms | B second ms | A last ms |
|---:|---:|---:|---:|---:|
| 5 | 4.853958 | 4.754708 | 4.761375 | 4.853750 |
| 7 | 4.945500 | 5.158167 | 5.155708 | 4.946750 |

Reject the joint width policy. The small isolated width-five improvement lacks a real-workload qualification. Width seven regressed on both legs.

### Server checks

The native Qwen4-35B-A3B UD-Q4_K_S MTP-3 driver and plain Metal matched all 320 generated IDs across prose, code, cold edit, warm edit and a 4,096-ID prompt. Each request used greedy strict mode, 64 output tokens, context 4,608 and eight workers. The warm prompt appended three tokens to the 1,219-token cold edit. Both arms reported 1,219 cached tokens. The Metal host trace recorded 620 barriers for 895 dispatches at one row and 690 for 945 at four rows. The existing encoder already groups several independent projections.

A separate baseline DFlash2 depth-five check on a different edit pair failed. The cold edit diverged at zero-based output index 3 (plain token 314, speculative 281). That process logged Metal prefill but zero Metal step timings. The second edit reused zero tokens. This run cannot establish same-backend parity or qualify DFlash2. The discrepancy remains unresolved.

### Qwen4 scheduling ABBA

A uses the original schedule with native MTP-3. Each arm ran all five strict requests in the same order in a fresh process. The table gives server-reported tok/s with host timing enabled. The prefill column measures 4,096 tokens. The remaining columns measure generation of 64 IDs. Compilation overlapped parts of the run. The first two experiments share a control arm. The last comparison sets `OXE_METAL_PLE_ASYNC_L0=0` on both arms and selects `OXE_METAL_STEP_SCHEDULE=single` on B.

| Experiment | Arm | 4K prefill | Prose | Code | Cold edit | Warm edit | 4K decode |
|---|---|---:|---:|---:|---:|---:|---:|
| Metal Z | A1 | 692.16 | 68.62 | 95.28 | 76.49 | 96.46 | 149.49 |
| Metal Z | B1 | 658.33 | 68.99 | 92.32 | 73.28 | 99.28 | 147.45 |
| Metal Z | B2 | 685.98 | 71.25 | 94.86 | 74.99 | 99.66 | 153.03 |
| Metal Z | A2 | 728.64 | 72.37 | 99.66 | 75.72 | 97.9 | 151.45 |
| Resource barriers | A1 | 728.64 | 72.37 | 99.66 | 75.72 | 97.9 | 151.45 |
| Resource barriers | B1 | 725.67 | 69.38 | 92.58 | 76.2 | 98.1 | 150.49 |
| Resource barriers | B2 | 726.1 | 67.78 | 96.48 | 50.17 | 97.06 | 151.98 |
| Resource barriers | A2 | 742.97 | 72.83 | 100.73 | 76.53 | 98.53 | 152.5 |
| Single buffer | A1 | 733.98 | 72.08 | 97.59 | 77.76 | 98.01 | 150.73 |
| Single buffer | B1 | 737.1 | 70.5 | 101.07 | 74.92 | 95.41 | 148.8 |
| Single buffer | B2 | 725.03 | 68.33 | 97.74 | 74.74 | 95.94 | 149.85 |
| Single buffer | A2 | 725.39 | 69.01 | 99.65 | 75.15 | 97.05 | 149.36 |

* The Metal Z experiment disabled CPU overlap and used the existing Metal dense path. It lost both 4K prefill legs. The warm edit diverged from the original plain build at output index 24 in both B arms. This path changes input precision. The cold 4K trace was one 40-layer submission at base zero. The overlap code has two encoder boundaries per recurrent layer around one CPU SGEMM. Prefix expansion runs only for nonzero base. State copy-back is conditional on the scratch buffer failing to alias graph state. Charging all three costs unconditionally to this workload would overstate the opportunity.
* The resource experiment limited barriers to bound resources at recurrent convolution, GDN, recurrent normalization and compact routing. Other joins retained scope barriers, including indirect dispatch dependencies. Prose and code slowed in both legs. One cold edit dropped to 50.17 tok/s. The run included compilation and Metal unit tests, so the size of this outlier cannot be attributed to the barrier change alone.
* The single-buffer trace confirmed one submission instead of two with asynchronous layer zero disabled. Both cold and warm edit legs slowed. The layer-three split and asynchronous default remain unchanged.

For each experimental binary, both Metal Z arms and both resource-barrier arms matched all 320 IDs from their respective plain controls. The Metal Z warm-edit difference also occurred in its own plain decode. That comparison isolates a change between prefill implementations. It provides no independent measure of numerical accuracy.

### Relaxed-mode checks

These are single passes on the retained paths during compilation. Each value is decode tok/s for 64 generated IDs. MiniCPM5 used DSpark depth five and Qwen4 used native MTP-3. The fast requests used the fast alias. Turbo used the explicit request mode because a turbo alias alone was unconfigured. Earlier requests using the unconfigured suffix were excluded from turbo results.

| Model and mode | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 fast | 68.31 | 118.32 | 86.90 | 103.10 | 78.52 |
| MiniCPM5 turbo | 68.51 | 119.15 | 86.69 | 102.55 | 77.86 |
| Qwen4 fast | 72.14 | 99.05 | 73.46 | 99.18 | 103.19 |
| Qwen4 turbo | 67.08 | 87.49 | 96.54 | 110.03 | 142.53 |

Relaxed outputs can differ from strict. These samples do not qualify new defaults.

## Scope and limits

Only MiniCPM5 flash decode and its launch dimensions change at runtime. Eight adjacent heads share reads within a row. Cross-row KV sharing, matrix-tile trunk and head replacements, adaptive panel selection, concurrent MiniCPM5 dispatch, GPU feature gathering, draft attention changes and predecoded weight headers remain open. A draft rotation table prototype was built without a qualifying timing run and discarded. The Qwen4 work did not replace the complete dependency schedule, prefix expansion or state ownership. No exhaustive depth, batch or QSA sweep was completed. No new backend or relaxed default is enabled.
