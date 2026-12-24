# Wave 7 Apple M4 Pro decode qualification

**The monotonic speed gate remains open.** These are development measurements on
macOS, Apple M4 Pro with 48 GiB unified memory. They do not qualify a release
or change the default pruning or token-lock policies.

All 11 configurations passed 320/320 strict comparisons. Across 440
timed arms, 13 of the 44 non-JSON workload comparisons met the requested
order. The same prompts recur across configurations. This fraction is
descriptive and does not estimate the probability of success.

- Qwen4 MTP depth 3 reached 25 rows in every mode on repeated code. All
  six speculative arms finished in three calls, down from four. Turbo
  reached 164.2 tok/s. Increasing MTP depth to 4 reduced turbo Rust from
  91.4 to 76.1 tok/s. Reducing DFlash2 depth from 7 to 5 limited copy
  acceptance to five drafts. Neither sweep justified a new default.
- MiniCPM5 reached about 191 tok/s with 16-row repeated-code bursts.
  With a function signature appended to the warm edit, turbo produced
  checked addition and measured 74.2 tok/s with pruning off and 93.3
  with pruning on. Both fall short of 130 tok/s.
- Nanbeige Loop-1 self-drafting ordered the four speed probes, but even
  turbo trailed plain decoding on prose and Rust. The deferred-head and
  cascade runs each had inversions. No Nanbeige policy change ships.

## What changed

The generator used to pass a single strict-greedy bit. That lost the
distinction between a sampled request falling back to greedy verification
and a genuinely greedy request running relaxed controls. Metal now uses
request temperature for wide native SAM and WorkspaceSam eligibility,
independent of the head's strict flag. Sampled, custom and triple verification
retain their existing restrictions. A linear greedy Metal copy disables
pruning, QSA truncation and relaxed substitutions for verification, then
restores the controls before propagating any error. KV produced before
the burst keeps its original taint.

A second cap limited a cold local match to 15 drafts until the moving
acceptance rate reached 0.8. A full 64-token suffix match can now supply
24 drafts immediately on an eligible wide path, within the graph, expert,
output and context limits. Short matches retain the ramp. DFlash2 has a
separate streak gate and already protects copy rounds.

An intermediate MTP run with only the eligibility and routing changes
gave 162.4 / 160.6 / 161.0 tok/s on repeated code. All six speculative
passes accepted at most 15 drafts per call. Rust gave 101.9 / 96.9 / 92.4
with 20 / 21 / 23 calls per pass and a maximum of three accepted drafts.
That inversion cannot be explained solely by a 16-row limit.

## Method

Build the server library tests with `cargo test --locked --release -p server
--features flash --lib --no-run`, incremental compilation disabled, release
LTO off and eight codegen units. Run `native_metal_modes_abba --ignored
--nocapture --test-threads=1` on the test executable. Use a separate process
per configuration with `OXE_METAL=auto`, `OXE_PREWARM=1`, eight threads,
5,120 context slots and `OXE_TEST_MODEL` pointing to the target GGUF.

- Qwen4 35B A3B UD-Q4_K_S uses the same first shard for `OXE_MODEL_QWEN4`.
  Compare built-in MTP depth 3 with `OXE_TEST_DRAFT` set to DFlash2 BF16
  at depth 7.
- MiniCPM5 15B A2.5B Q4_K_M uses the DSpark sidecar, seven draft tokens
  and 16 verification lanes. Test `OXE_MINI_METAL_PRUNE=off` and `on`.
  Fixed DSpark fast mode preserves full routing. Enabling the switch does
  not force pruning on protected copies.
- Nanbeige 4.3 3B Q6_K uses `OXE_NANBEIGE_SPEC=loop1` without a sidecar
  or the DFlash2 Q4_K_M sidecar with `OXE_NANBEIGE_SPLIT_VERIFY=auto`.
  The latter permits deferred-head split verification. Cascade and deferred
  head are alternative paths. Metal resident prompt processing does not
  imply Metal decode.

The Wave 6 raw continuation prompts cover foggy-lake prose, a Rust
duplicate finder, an offset edit, repeated Rust functions and an unfinished
JSON call. The edit restores the first 512 tokens after prefilling a
different suffix. Repeated code is a verbatim continuation probe. The
fixture repeats enough source to reach 4,096 input tokens with each
tokenizer. Each arm restores one strict prompt snapshot and starts from
the same prefill winner. The nested ABBA order is plain strict, speculative
strict, fast, turbo, turbo, fast, speculative strict, plain strict.

Rates divide total decoded winners by total elapsed seconds for both
passes. The second table gives **winners in milliseconds** for each pass
and maximum accepted drafts per call. The timer excludes prefill, restore,
text conversion and the seed. A final speculative call can cross 64 winners.
The strict comparisons use exactly the first 64 post-seed IDs in each case
and compare both speculative arms and the final plain arm to the first
plain arm. Hashes cover 320 little-endian u32 IDs in table order. They
measure within-backend token parity. They do not measure full-logit error.
Ordered means turbo > fast ≥ strict on unrounded rates, with no tolerance.
Two passes cannot establish a universal ordering.

Run `native_metal_alternate_abba` with the same settings to compare MTP
depth 4 and DFlash2 depth 5 on Qwen4, append a Rust function signature
to the MiniCPM5 edit, or turn off deferred evaluation in the two relaxed
Nanbeige DFlash2 arms to exercise cascade. These are separate processes,
so compare modes within each run. Cache temperature, CPU scheduling and
the adaptive cost model can vary across passes. The test does not time
HTTP, lazy loading or end-of-generation handling. It deliberately continues
past stop markers.

The release test binary was built on top of `8cb7afcc`. The final source
retains the strict-only engine hook and names the three width policies
explicitly to leave resident CPU cold-copy behavior unchanged. Those
changes preserve the measured Metal decisions. The Wave 6 note is
historical. Its per-mode plain baselines, generation budget and request
flags differ from this nested comparison.

## Quality and interpretation

The prose continuations were readable in the inspected samples. Turbo
MTP continued “a man stood on the dock, staring into the water. He was
waiting for someone.” MiniCPM5 with pruning enabled wrote “a man stood
on the shore, his face half-hidden by the brim of his hat.” Nanbeige
with deferred head wrote “a figure emerged—tall, cloaked in silver mist,
holding a staff that pulsed with light.”

For the unfinished JSON prompt, parse the supplied object prefix plus
the generated continuation with a JSON decoder and inspect the first
complete object. All 44 relaxed first objects parsed. Qwen4 and MiniCPM5 produced
`{"name":"add","arguments":{"a":17,"b":25}}`. Nanbeige used
`{"name":"add","arguments":{"numbers":[17,25]}}`. The fixed-length
streams contain extra text or control tokens. Parsing the first object
does not certify a JSON-only response.

The Rust smoke check extracts the first brace-balanced function, including
its supplied signature, and runs `rustc --edition=2021 --crate-type=lib
--emit=metadata`. The test never executes generated code. Qwen4 MTP
produced `if a > b { a } else { b }` and MiniCPM5 produced `a.max(b)`.
Nanbeige returned a placeholder comment instead of an integer. The longer
duplicate-finder task is a separate test. Qwen4 strict used a u32 as a
vector index, and some turbo samples ended before the closing brace.
MiniCPM5 used a hash set. Nanbeige referred to an undefined iterator.
The larger-of-two function compiled in 24 of 33 samples. The duplicate
finder compiled in all 32 MiniCPM5 samples and none of the 56 Qwen4 and
Nanbeige samples, including 10 truncated outputs. Compilation does not
establish semantic correctness.

The apparent 133.9 tok/s MTP depth-3 turbo warm-edit gain came with
a repeated unchecked `x + 7`. Strict and fast produced
`x.checked_add(7).unwrap()`. Depth-7 DFlash2 preserved checked addition
in both turbo passes. The original MiniCPM5 edit immediately emitted an
end marker. Nanbeige Loop-1 turbo repeated the instruction. Neither
is evidence of useful rewrite speed. There was no controlled HYDRA
ablation, so the 16-row results measure the combined DSpark configuration.

## Physical measurements

### Qwen4 MTP depth 3

Strict 320/320 SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 15 | 52.0 | 69.7 | 70.9 | 81.1 | Yes |
| Rust | 21 | 52.5 | 103.6 | 97.6 | 91.4 | No |
| Warm edit | 730 | 50.9 | 95.0 | 87.1 | 133.9 | No |
| Repeated code | 4096 | 47.3 | 164.5 | 163.8 | 164.2 | No |
| JSON | 24 | 53.5 | 104.2 | 88.3 | 82.4 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 1227.589 / 64 in 1231.640 | 64 in 926.841 / 64 in 909.555 | 64 in 916.882 / 64 in 889.619 | 64 in 793.244 / 64 in 784.541 | 3/3/3 |
| Rust | 64 in 1233.473 / 64 in 1203.665 | 64 in 618.033 / 64 in 617.145 | 64 in 655.645 / 64 in 656.042 | 64 in 685.379 / 64 in 715.180 | 3/3/3 |
| Warm edit | 64 in 1276.735 / 64 in 1237.957 | 64 in 625.460 / 64 in 721.428 | 64 in 662.030 / 64 in 808.253 | 64 in 486.171 / 64 in 469.905 | 7/9/15 |
| Repeated code | 64 in 1367.489 / 64 in 1340.908 | 64 in 388.127 / 64 in 389.992 | 64 in 390.148 / 64 in 391.388 | 64 in 390.042 / 64 in 389.480 | 24/24/24 |
| JSON | 64 in 1193.506 / 64 in 1200.904 | 64 in 625.703 / 64 in 602.141 | 64 in 723.817 / 64 in 726.349 | 64 in 741.421 / 64 in 811.509 | 10/5/3 |

### Qwen4 MTP depth 4

Strict 320/320 SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 15 | 51.7 | 60.8 | 69.9 | 69.2 | No |
| Rust | 21 | 52.0 | 85.3 | 75.4 | 76.1 | No |
| Warm edit | 730 | 50.9 | 108.1 | 104.3 | 107.9 | No |
| Repeated code | 4096 | 47.5 | 164.8 | 164.1 | 164.0 | No |
| JSON | 24 | 52.7 | 103.0 | 102.6 | 116.0 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 1285.401 / 64 in 1191.221 | 64 in 1001.775 / 64 in 1105.011 | 64 in 900.586 / 64 in 929.911 | 64 in 858.068 / 64 in 992.913 | 4/4/4 |
| Rust | 64 in 1230.591 / 64 in 1230.571 | 64 in 760.108 / 64 in 740.271 | 64 in 951.381 / 64 in 746.962 | 64 in 852.421 / 64 in 828.654 | 4/4/4 |
| Warm edit | 64 in 1269.134 / 64 in 1245.397 | 64 in 587.121 / 64 in 596.676 | 64 in 612.151 / 64 in 615.262 | 64 in 580.540 / 64 in 605.639 | 5/5/5 |
| Repeated code | 64 in 1372.201 / 64 in 1322.190 | 64 in 388.567 / 64 in 388.351 | 64 in 390.200 / 64 in 390.027 | 64 in 390.176 / 64 in 390.278 | 24/24/24 |
| JSON | 64 in 1240.522 / 64 in 1189.241 | 64 in 621.788 / 64 in 620.370 | 64 in 627.886 / 64 in 619.647 | 64 in 584.480 / 64 in 518.695 | 8/5/15 |

### Qwen4 DFlash2 depth 7

Strict 320/320 SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 15 | 51.4 | 54.2 | 53.9 | 56.5 | No |
| Rust | 21 | 52.8 | 79.9 | 83.5 | 92.5 | Yes |
| Warm edit | 730 | 51.7 | 76.2 | 72.3 | 100.0 | No |
| Repeated code | 4096 | 45.8 | 147.1 | 148.4 | 148.4 | Yes |
| JSON | 24 | 51.9 | 76.9 | 42.8 | 79.4 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 1265.620 / 64 in 1222.554 | 64 in 1200.406 / 64 in 1159.149 | 64 in 1277.367 / 64 in 1099.171 | 64 in 1221.346 / 64 in 1042.687 | 4/3/3 |
| Rust | 64 in 1229.328 / 64 in 1196.643 | 64 in 813.625 / 64 in 788.431 | 64 in 770.272 / 64 in 763.488 | 64 in 682.413 / 64 in 701.547 | 7/7/7 |
| Warm edit | 64 in 1281.290 / 64 in 1193.805 | 64 in 854.836 / 64 in 825.412 | 64 in 901.264 / 64 in 869.589 | 64 in 634.116 / 64 in 646.463 | 10/8/24 |
| Repeated code | 64 in 1377.502 / 64 in 1418.103 | 64 in 405.180 / 64 in 464.996 | 64 in 421.141 / 64 in 441.600 | 64 in 429.444 / 64 in 432.996 | 24/24/24 |
| JSON | 64 in 1224.027 / 64 in 1242.974 | 64 in 814.460 / 64 in 849.535 | 64 in 1988.324 / 64 in 1001.409 | 64 in 820.179 / 64 in 791.254 | 10/6/15 |

### Qwen4 DFlash2 depth 5

Strict 320/320 SHA-256 `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 15 | 52.4 | 45.8 | 56.1 | 59.4 | Yes |
| Rust | 21 | 51.9 | 84.1 | 85.1 | 91.0 | Yes |
| Warm edit | 730 | 50.7 | 80.8 | 79.1 | 95.0 | No |
| Repeated code | 4096 | 46.5 | 129.0 | 124.3 | 121.0 | No |
| JSON | 24 | 50.6 | 78.2 | 71.4 | 68.4 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 1228.488 / 64 in 1215.773 | 64 in 1278.518 / 64 in 1514.436 | 64 in 1225.391 / 64 in 1056.772 | 64 in 1108.927 / 64 in 1045.040 | 4/3/3 |
| Rust | 64 in 1203.617 / 64 in 1263.524 | 64 in 755.811 / 64 in 766.500 | 64 in 755.160 / 64 in 748.172 | 64 in 695.049 / 64 in 712.316 | 5/5/5 |
| Warm edit | 64 in 1223.697 / 64 in 1301.030 | 64 in 759.658 / 64 in 823.808 | 64 in 788.576 / 64 in 830.495 | 64 in 673.146 / 64 in 674.617 | 5/5/5 |
| Repeated code | 64 in 1398.490 / 64 in 1352.031 | 64 in 490.328 / 64 in 502.119 | 64 in 501.158 / 64 in 528.378 | 64 in 509.568 / 64 in 548.444 | 5/5/5 |
| JSON | 64 in 1241.000 / 64 in 1287.599 | 64 in 786.068 / 64 in 850.786 | 64 in 866.952 / 64 in 926.466 | 64 in 880.158 / 64 in 991.938 | 5/5/5 |

### MiniCPM5 pruning off

Strict 320/320 SHA-256 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 79.2 | 82.0 | 81.6 | 82.5 | No |
| Rust | 24 | 82.9 | 109.9 | 109.5 | 115.0 | No |
| Warm edit | 591 | 74.6 | 77.9 | 78.2 | 73.8 | No |
| Repeated code | 4096 | 68.6 | 191.2 | 190.5 | 190.6 | No |
| JSON | 22 | 82.9 | 93.2 | 95.9 | 95.0 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 849.897 / 64 in 766.104 | 64 in 774.998 / 64 in 785.582 | 64 in 783.292 / 64 in 785.631 | 65 in 792.854 / 65 in 783.748 | 3/3/2 |
| Rust | 64 in 776.575 / 64 in 767.061 | 64 in 569.975 / 64 in 595.119 | 64 in 591.498 / 64 in 577.487 | 65 in 565.519 / 65 in 565.342 | 5/5/5 |
| Warm edit | 64 in 913.414 / 64 in 803.439 | 64 in 819.022 / 64 in 823.093 | 64 in 824.597 / 64 in 813.056 | 64 in 875.615 / 66 in 886.331 | 5/4/5 |
| Repeated code | 64 in 1007.995 / 64 in 856.858 | 64 in 336.011 / 64 in 333.602 | 64 in 335.929 / 64 in 336.120 | 64 in 335.198 / 64 in 336.273 | 15/15/15 |
| JSON | 64 in 775.243 / 64 in 768.261 | 64 in 699.968 / 64 in 673.782 | 64 in 661.454 / 64 in 673.266 | 64 in 659.633 / 64 in 687.961 | 7/7/7 |

### MiniCPM5 pruning on

Strict 320/320 SHA-256 `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 78.9 | 81.4 | 81.8 | 95.0 | Yes |
| Rust | 24 | 84.1 | 104.3 | 105.8 | 121.9 | Yes |
| Warm edit | 591 | 75.1 | 80.0 | 78.8 | 86.2 | No |
| Repeated code | 4096 | 66.9 | 192.0 | 191.2 | 192.0 | No |
| JSON | 22 | 84.7 | 94.3 | 94.5 | 90.8 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 875.849 / 64 in 747.306 | 64 in 783.855 / 64 in 787.791 | 64 in 776.471 / 64 in 789.205 | 64 in 673.146 / 64 in 673.955 | 3/3/3 |
| Rust | 64 in 764.749 / 64 in 757.358 | 64 in 570.392 / 64 in 656.648 | 64 in 585.413 / 64 in 624.795 | 64 in 531.976 / 64 in 518.434 | 5/5/6 |
| Warm edit | 64 in 917.648 / 64 in 786.071 | 64 in 814.246 / 64 in 785.437 | 64 in 801.737 / 66 in 847.113 | 64 in 820.629 / 64 in 663.457 | 5/4/6 |
| Repeated code | 64 in 1032.959 / 64 in 880.720 | 64 in 332.908 / 64 in 333.746 | 64 in 334.328 / 64 in 335.150 | 64 in 331.474 / 64 in 335.285 | 15/15/15 |
| JSON | 64 in 754.340 / 64 in 757.217 | 64 in 679.092 / 64 in 677.905 | 64 in 647.184 / 64 in 706.812 | 65 in 689.467 / 64 in 730.662 | 7/7/7 |

### MiniCPM5 code prefix, pruning off

Strict 320/320 SHA-256 `72fa89c100271c9ef07f3a569bc9b4f20ff396bc605ca93eef2b499a96eab5a6`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 78.2 | 83.9 | 82.4 | 83.4 | No |
| Rust | 24 | 83.1 | 102.9 | 110.9 | 107.0 | No |
| Warm edit | 605 | 75.3 | 81.3 | 81.0 | 74.2 | No |
| Repeated code | 4096 | 67.2 | 190.9 | 190.7 | 190.6 | No |
| JSON | 22 | 83.8 | 94.0 | 97.3 | 98.3 | Yes |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 882.595 / 64 in 753.232 | 64 in 778.088 / 64 in 747.129 | 64 in 778.342 / 64 in 775.649 | 65 in 781.443 / 65 in 777.143 | 2/2/2 |
| Rust | 64 in 775.260 / 64 in 765.390 | 64 in 586.246 / 64 in 657.836 | 64 in 585.181 / 64 in 568.844 | 64 in 585.412 / 64 in 610.755 | 5/5/5 |
| Warm edit | 64 in 905.346 / 64 in 795.478 | 66 in 828.181 / 65 in 782.316 | 66 in 833.936 / 65 in 783.505 | 64 in 859.885 / 64 in 865.394 | 15/15/8 |
| Repeated code | 64 in 1021.783 / 64 in 882.374 | 64 in 335.916 / 64 in 334.695 | 64 in 336.459 / 64 in 334.784 | 64 in 335.338 / 64 in 336.356 | 15/15/15 |
| JSON | 64 in 775.273 / 64 in 752.247 | 64 in 697.990 / 64 in 663.270 | 64 in 661.724 / 64 in 653.347 | 64 in 642.530 / 64 in 659.536 | 7/7/7 |

### MiniCPM5 code prefix, pruning on

Strict 320/320 SHA-256 `72fa89c100271c9ef07f3a569bc9b4f20ff396bc605ca93eef2b499a96eab5a6`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 78.0 | 80.5 | 80.3 | 95.5 | No |
| Rust | 24 | 84.7 | 104.0 | 107.4 | 119.1 | Yes |
| Warm edit | 605 | 74.9 | 81.7 | 79.3 | 93.3 | No |
| Repeated code | 4096 | 68.2 | 191.7 | 191.4 | 190.8 | No |
| JSON | 22 | 83.4 | 93.5 | 93.5 | 91.0 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 883.952 / 64 in 757.287 | 64 in 771.093 / 64 in 819.510 | 64 in 770.805 / 64 in 822.948 | 65 in 678.095 / 65 in 683.078 | 2/2/3 |
| Rust | 64 in 765.927 / 64 in 744.719 | 65 in 580.897 / 64 in 659.521 | 64 in 571.779 / 65 in 629.727 | 64 in 530.588 / 64 in 543.700 | 5/5/5 |
| Warm edit | 64 in 933.963 / 64 in 775.719 | 66 in 825.586 / 65 in 777.474 | 66 in 837.962 / 65 in 814.215 | 65 in 696.943 / 65 in 696.963 | 15/15/15 |
| Repeated code | 64 in 1001.844 / 64 in 876.170 | 64 in 332.830 / 64 in 334.881 | 64 in 334.313 / 64 in 334.566 | 64 in 335.157 / 64 in 335.548 | 15/15/15 |
| JSON | 64 in 769.553 / 64 in 764.514 | 64 in 694.666 / 64 in 674.653 | 64 in 667.027 / 64 in 701.534 | 65 in 691.999 / 64 in 725.539 | 7/7/7 |

### Nanbeige Loop-1

Strict 320/320 SHA-256 `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 31.3 | 11.1 | 12.8 | 13.6 | Yes |
| Rust | 26 | 29.0 | 13.0 | 14.5 | 16.2 | Yes |
| Warm edit | 763 | 31.0 | 22.4 | 23.0 | 74.1 | Yes |
| Repeated code | 4096 | 22.7 | 53.1 | 57.5 | 97.8 | Yes |
| JSON | 25 | 26.5 | 16.6 | 22.1 | 18.7 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 2089.966 / 64 in 1998.863 | 64 in 5904.416 / 64 in 5617.742 | 64 in 4965.188 / 64 in 5031.796 | 64 in 4751.806 / 64 in 4655.040 | 2/2/2 |
| Rust | 64 in 2506.412 / 64 in 1914.326 | 64 in 5297.213 / 64 in 4570.939 | 64 in 4618.119 / 64 in 4233.244 | 68 in 4037.730 / 68 in 4363.113 | 9/9/9 |
| Warm edit | 64 in 2157.264 / 64 in 1970.453 | 66 in 3010.263 / 66 in 2880.790 | 66 in 2899.969 / 66 in 2843.015 | 68 in 916.078 / 68 in 919.729 | 18/18/6 |
| Repeated code | 64 in 2708.995 / 64 in 2918.727 | 64 in 1452.889 / 64 in 959.750 | 64 in 1552.997 / 64 in 673.280 | 64 in 656.302 / 64 in 652.919 | 31/31/31 |
| JSON | 64 in 2747.275 / 64 in 2085.999 | 64 in 4182.277 / 64 in 3515.940 | 75 in 3357.874 / 75 in 3424.015 | 64 in 3503.060 / 64 in 3346.531 | 7/11/9 |

### Nanbeige DFlash2 deferred head

Strict 320/320 SHA-256 `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 32.8 | 24.0 | 25.3 | 28.2 | Yes |
| Rust | 26 | 25.5 | 26.7 | 33.2 | 27.6 | No |
| Warm edit | 763 | 30.4 | 37.0 | 46.0 | 40.9 | No |
| Repeated code | 4096 | 22.6 | 64.3 | 55.7 | 67.1 | No |
| JSON | 25 | 22.3 | 27.9 | 24.2 | 32.2 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 1864.626 / 64 in 2036.666 | 64 in 2474.120 / 64 in 2866.624 | 64 in 2339.360 / 64 in 2725.659 | 64 in 2199.798 / 64 in 2335.897 | 3/3/3 |
| Rust | 64 in 2208.341 / 64 in 2813.910 | 64 in 2484.760 / 64 in 2310.533 | 64 in 2105.224 / 64 in 1753.855 | 64 in 2873.761 / 64 in 1767.368 | 5/4/5 |
| Warm edit | 64 in 2040.070 / 64 in 2168.156 | 69 in 2113.128 / 69 in 1618.914 | 69 in 1452.709 / 69 in 1548.999 | 69 in 1615.807 / 69 in 1755.246 | 15/15/15 |
| Repeated code | 64 in 2564.943 / 64 in 3098.038 | 64 in 1075.189 / 64 in 914.794 | 64 in 1003.234 / 64 in 1296.776 | 64 in 962.384 / 64 in 944.255 | 15/15/15 |
| JSON | 64 in 2217.213 / 64 in 3524.427 | 64 in 1999.620 / 67 in 2695.248 | 64 in 3444.182 / 68 in 2010.456 | 68 in 2178.344 / 68 in 2050.152 | 5/5/5 |

### Nanbeige DFlash2 cascade

Strict 320/320 SHA-256 `553d924b21b2cc28e4b79bd768346f015ce6ce1d4b3fb5ad06ac845f5f058d3c`.

| Workload | Input | Plain | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|---:|---:|---|
| Prose | 16 | 27.6 | 24.5 | 19.7 | 21.3 | No |
| Rust | 26 | 26.3 | 30.2 | 26.8 | 28.3 | No |
| Warm edit | 763 | 22.3 | 41.4 | 37.6 | 36.2 | No |
| Repeated code | 4096 | 24.2 | 64.4 | 66.8 | 57.6 | No |
| JSON | 25 | 27.2 | 31.0 | 32.8 | 32.7 | No |

| Workload | Plain | Strict | Fast | Turbo | Peak accepted S/F/T |
|---|---|---|---|---|---|
| Prose | 64 in 2448.089 / 64 in 2197.860 | 64 in 2667.941 / 64 in 2560.539 | 65 in 3364.534 / 65 in 3219.080 | 65 in 3259.257 / 65 in 2856.027 | 3/3/3 |
| Rust | 64 in 2251.782 / 64 in 2621.116 | 64 in 2158.394 / 64 in 2074.685 | 64 in 2395.390 / 64 in 2376.659 | 64 in 2287.182 / 64 in 2232.816 | 5/5/5 |
| Warm edit | 64 in 2854.470 / 64 in 2878.116 | 69 in 1480.154 / 69 in 1856.262 | 66 in 1670.059 / 66 in 1843.138 | 65 in 1660.451 / 66 in 1956.532 | 15/15/15 |
| Repeated code | 64 in 2629.395 / 64 in 2656.179 | 64 in 1056.852 / 64 in 931.500 | 64 in 981.008 / 64 in 935.096 | 64 in 1315.343 / 64 in 905.353 | 15/15/15 |
| JSON | 64 in 2166.325 / 64 in 2539.234 | 64 in 1933.846 / 67 in 2292.298 | 65 in 1916.199 / 65 in 2047.560 | 65 in 1949.764 / 65 in 2027.485 | 5/5/5 |
