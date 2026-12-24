# V0910-3 on Apple M4 Pro

The throughput and dispatch targets were missed. These are development measurements for the stacked branch. The single-threadgroup kernels reduce parallelism enough to outweigh the dispatch savings. They remain opt-in.

## Setup

A is `60c2e01cc76dd9ffb171407d6a8841b4c03fd80a`. B uses the default certified head, reachable-row verification and concurrent fused normalization. Both use Apple Silicon macOS, Rust 1.99, release builds with Flash, incremental compilation and LTO disabled, and eight codegen units. The batch harness uses the same 64-tick fixture for both builds.

The timing block predates the rebase onto `bb25fea9` after #702 merged. Both arms used the same DSpark implementation from `60c2e01c`. The measurements do not establish the throughput of the later DSpark changes on main.

Each arm starts a new loopback server per configuration, with shared packed weights, temperature zero, seed 42, repetition penalty 1, EOS ignored and idle reprefill disabled. No builds run during ABBA. Rates come from the completion timings. The prefill rows measure the whole prompt. All other rates measure generated tokens per second. Change compares the arithmetic means of the two B and two A runs.

- Qwen4-35B-A3B UD-Q4_K_S uses the existing R4 sidecar with 256 experts per layer, context 21,504 and reasoning disabled. Plain disables speculation. The other modes use the default drafter. Inputs come from `tools/lab/m4-night/live.py` with the historical source at `v0.5.18`. Input/output lengths are 4,096/64, prose 44/128, code 53/160, edit 985/192. Warm repeats the edit in the same session with 985 cached tokens. All other requests start with zero cached tokens.
- MiniCPM5-15B-A2.5B Q4_K_M uses context 8,192 and either plain decode or the DSpark draft. The prose and code prompts are `prose` and `fresh` from `tools/lab/wave5_spec.py`, with 23 and 323 input tokens. The 4K case repeats the tokenized prose prompt to 4,096 tokens. Each completion returns 65 IDs.
- The separate batch test runs 64 synchronized steps per width after short independent prompts. It checks full-vocabulary digests for score-returning rows, compares compact winners to individual greedy decoding and asserts the Metal allocation count at each tick after tick 4.

## Dispatch telemetry

Separate plain runs use `OXE_METAL_STEP_PROFILE=host`. Entries are medians over steps 4 through 64 of each request. The 4K prompt ran first with 65 predictions followed by prose with 128. GPU span excludes CPU request handling. Counts are explicit buffer barriers and dispatches in the resident step encoder.

| Prompt | Build | Dispatches | Barriers | GPU ms |
|---|---|---:|---:|---:|
| 4K | A | 895 | 620 | 20.661 |
| 4K | B | 895 | 620 | 19.333 |
| Prose | A | 875 | 620 | 18.761 |
| Prose | B | 875 | 620 | 18.917 |

The single-row Q5 expert down projection already updates the residual. The new schedule combines the residual update and next normalization only where a separate expert post pass exists. Layer zero still hands off to PLE. The full head is tiled again after the first shortlist cap miss. The new defaults therefore leave steady-state M=1 dispatch counts unchanged.

## Separate diagnostics

These probes overlapped compilation and are excluded from the throughput tables.

- Forcing `OXE_METAL_ROUTE_TILES=1` gave 815 dispatches, 580 barriers and 21.022 ms after 4K. Adding `OXE_METAL_HC_RAISE=1` gave 734 dispatches, 499 barriers and 183.104 ms. The local low projection limits the entire HC block to one threadgroup. The corresponding short prose probe reached 5.73 tok/s.
- MiniCPM5 prose at 65 predictions measured 75.95 tok/s by default, 74.22 with `OXE_MINI_METAL_FINISH_NORM=1`, and 38.00 with both that flag and `OXE_MINI_METAL_ROUTE_TILES=1`. The resident single-row control already computes the norm in QKV and combines routed and shared output in one residual pass.
- The live head audit checked seven single-row calls. All seven produced 248,320 evaluated scores after the cap and matched the exhaustive head. There was no sustained head traffic saving. The [interval derivation](../plane-head-asm.md#resident-metal-screen) explains the bound, ties and overflow handling. The packed shader test checks all formats with the full vocabulary.
- The replay fixture produced SHA-256 `f63714e4dc6f93d6b23156599da1846adb2dfadb2ff3a3d80580de3600d1221f` for the control, default candidate, disabled screening, forced decode fusions and revised fused prefill. The initial SIMD prefill changed this digest and was replaced with a panel implementation that preserves the FP32 matrix sequence. The fixture checks copied logits for each reachable row and rejects skipped siblings. This digest covers the fixture, while the HTTP comparisons cover token IDs.
- After the synchronous return, device allocation varied by 0 B over ticks 4 through 64 in separate candidate runs for Qwen4 plain and speculative decode and MiniCPM5 plain and DSpark. MiniCPM5 verification temporarily borrows different lengths of tap storage. These no-copy views are released before sampling retained memory.

## ABBA results

Every strict HTTP response matched the opening plain control for its model and workload. The two candidate arms compared 2,944 Qwen4 and 780 MiniCPM5 output IDs in total. No CPU fallback was logged. Relaxed modes can change tokens and did not consistently equal or beat strict throughput on edits.

### Qwen4 plain

| Mode | Workload | A | B | B | A | Mean change |
|---|---|---:|---:|---:|---:|---:|
| strict | 4K prefill | 733.28 | 735.51 | 733.26 | 733.51 | +0.1% |
| strict | 4K decode | 47.61 | 48.63 | 46.77 | 46.67 | +1.2% |
| strict | prose | 53.24 | 53.31 | 53.35 | 51.68 | +1.7% |
| strict | code | 52.64 | 52.42 | 54.13 | 52.37 | +1.5% |
| strict | cold edit | 52.73 | 52.33 | 51.52 | 51.48 | -0.3% |
| strict | warm edit | 52.37 | 52.19 | 52.53 | 51.71 | +0.6% |

### Qwen4 speculative

| Mode | Workload | A | B | B | A | Mean change |
|---|---|---:|---:|---:|---:|---:|
| strict | 4K prefill | 708.52 | 712.20 | 708.39 | 713.03 | -0.1% |
| strict | 4K decode | 65.73 | 65.10 | 64.11 | 66.41 | -2.2% |
| strict | prose | 75.93 | 76.32 | 74.90 | 69.32 | +4.1% |
| strict | code | 81.00 | 81.03 | 79.37 | 78.40 | +0.6% |
| strict | cold edit | 138.68 | 137.93 | 136.37 | 138.95 | -1.2% |
| strict | warm edit | 165.86 | 164.23 | 162.99 | 165.17 | -1.2% |
| fast | 4K prefill | 747.76 | 747.06 | 742.03 | 748.90 | -0.5% |
| fast | 4K decode | 70.22 | 69.81 | 70.07 | 70.09 | -0.3% |
| fast | prose | 80.20 | 79.85 | 79.43 | 77.43 | +1.0% |
| fast | code | 84.74 | 85.22 | 79.06 | 83.41 | -2.3% |
| fast | cold edit | 139.12 | 137.19 | 138.28 | 138.03 | -0.6% |
| fast | warm edit | 159.91 | 162.06 | 161.40 | 161.11 | +0.8% |
| turbo | 4K prefill | 727.91 | 746.86 | 749.21 | 751.44 | +1.1% |
| turbo | 4K decode | 71.36 | 73.23 | 70.80 | 74.54 | -1.3% |
| turbo | prose | 88.35 | 88.54 | 77.06 | 88.55 | -6.4% |
| turbo | code | 82.05 | 90.39 | 84.64 | 91.79 | +0.7% |
| turbo | cold edit | 141.36 | 142.73 | 142.65 | 142.36 | +0.6% |
| turbo | warm edit | 160.04 | 163.94 | 162.41 | 162.76 | +1.1% |

### MiniCPM5 plain

| Mode | Workload | A | B | B | A | Mean change |
|---|---|---:|---:|---:|---:|---:|
| strict | prose | 74.14 | 74.04 | 74.87 | 74.17 | +0.4% |
| strict | code | 85.11 | 82.94 | 82.88 | 84.64 | -2.3% |
| strict | 4K prefill | 1002.02 | 1011.76 | 1012.40 | 1010.59 | +0.6% |
| strict | 4K decode | 61.67 | 63.00 | 60.56 | 62.42 | -0.4% |

### MiniCPM5 DSpark

| Mode | Workload | A | B | B | A | Mean change |
|---|---|---:|---:|---:|---:|---:|
| strict | prose | 69.32 | 67.86 | 70.88 | 68.40 | +0.7% |
| strict | code | 97.72 | 99.56 | 98.61 | 97.42 | +1.6% |
| strict | 4K prefill | 990.09 | 991.44 | 991.39 | 985.55 | +0.4% |
| strict | 4K decode | 128.54 | 129.30 | 130.80 | 128.77 | +1.1% |

### Qwen4 strict batch

All widths passed parity and retained 0 B of additional Metal allocations from tick 4 through 64 in all four arms. Rates are aggregate tok/s.

| Width | A | B | B | A | Mean change |
|---|---:|---:|---:|---:|---:|
| 1 | 53.751 | 52.973 | 52.310 | 53.600 | -1.9% |
| 2 | 84.741 | 81.750 | 84.204 | 82.953 | -1.0% |
| 4 | 115.161 | 112.622 | 113.404 | 113.535 | -1.2% |
| 8 | 119.061 | 118.722 | 117.863 | 118.448 | -0.4% |

## Additional MiniCPM5 ABBA with both fusions enabled

Only the B arms set both MiniCPM5 fusion flags to 1. The same three prompts and 65 predictions per request gave zero token-ID mismatches against A plain. The new router includes the shared expert projection in the single threadgroup. The lost parallelism is particularly expensive for narrow decode.

### MiniCPM5 plain, forced fusions

| Mode | Workload | A | B | B | A | Mean change |
|---|---|---:|---:|---:|---:|---:|
| strict | prose | 75.42 | 37.76 | 37.79 | 74.31 | -49.5% |
| strict | code | 83.62 | 39.73 | 39.71 | 83.60 | -52.5% |
| strict | 4K prefill | 1001.34 | 1006.99 | 1005.38 | 1006.03 | +0.2% |
| strict | 4K decode | 63.23 | 33.66 | 33.57 | 59.76 | -45.3% |

### MiniCPM5 DSpark, forced fusions

| Mode | Workload | A | B | B | A | Mean change |
|---|---|---:|---:|---:|---:|---:|
| strict | prose | 68.09 | 37.94 | 37.92 | 68.04 | -44.3% |
| strict | code | 98.78 | 61.59 | 61.61 | 97.12 | -37.1% |
| strict | 4K prefill | 991.29 | 990.77 | 979.24 | 990.89 | -0.6% |
| strict | 4K decode | 129.70 | 128.75 | 137.50 | 129.77 | +2.6% |
