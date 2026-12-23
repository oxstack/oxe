# Offline ordered BF16 search

Run on a quiet AArch64 Linux machine with clang and Python 3. The default CPU
is logical core 7. Choose another allowed CPU with `--cpu`. No model or DSP
runtime is required.

```sh
cd tools/oxe-superopt
python3 -B -m unittest
python3 superopt.py --verify --out /tmp/verify
git show 1a12f9b4:crates/qwen4exp/src/fitq_engine/fitq_bf16.S >/tmp/base.S
python3 superopt.py --source /tmp/base.S --rounds 7 --out /tmp/search
```

Omit `--source` to use the current production kernel. Each candidate keeps
the same dispatch and decode function. The generator varies K unroll, input
loads and L1 prefetch. Two-lane loads use a D register to avoid reading beyond
K. Eight steps reuse the Q registers in two groups of four. Separate FP32
multiply and add instructions preserve ascending K within each output lane.

Clang assembles the portable symbol wrapper for Mach-O and links a native
executable. Only the native binary runs. The scalar oracle disables contraction
and vectorization, checks T=1..8 and K=1..31, and compares every byte including
stride padding. Guard pages follow weights, input and output. A fault or a
mismatch disqualifies the kernel across all five outer-loop widths.

Version 3 traverses a 4 MiB weight matrix with K=2048 and N=1024.
It reports median nanoseconds per token per eight output channels.
The baseline streams all 1,024 columns before advancing eight tokens.
The other widths bound that traversal. The weighted score uses B1 (35%),
B4 (25%), B12 (15%), 128-token prefill (15%) and a seven-token tail (10%).
B12 exercises a full tile followed by a partial tile. Any median above
baseline disqualifies a candidate, even with a lower overall score.
Ties favor baseline, then kernel name and stripe width.
The oracle also checks the four-panel decoder with guarded inputs and outputs for K=1..31.
After warmup the driver waits for five readings within 2 °C on systems with
CPU thermal sensors. The JSON records temperatures, shuffled round samples,
medians, regressions and the winner. Ordering and scoring are deterministic
for a given set of measurements. Live timings vary.

A winning candidate produces a raw assembly file alongside the JSON. Apply its
N width separately in the caller. Recheck full-model logits before promotion.

## Snapdragon X Plus measurements

The [v3 scorecard](xplus-v3.json) records three shuffled rounds at 8 ms per
workload on core 7. The baseline won at 1228.938 ns per token per
eight channels. Every generated configuration regressed on at least one
workload. The production kernel remains unchanged.

### Earlier prefill-only search

Compared with `1a12f9b4` on Linux AArch64, eight Oryon cores and Hexagon
v73. See [all 121 schedules](xplus.json). The CPU 7 median over seven
shuffled rounds fell from 6,255.268 to 6,188.002 ns per call. Logical
weight throughput rose from 5.238 to 5.295 GB/s. The winner uses two groups
of four K lanes, a 256-byte prefetch and 128-column stripes. The lead is small.
All 24 generated kernels and the original passed the native oracle.

### Qwen4 FITQ2

Build the release `fitq-qwen4` example with `npu-device`. Use a verified
immutable 3 bpw checkpoint and the default counting prompt, with
`--npu on --threads 8 --placement all --prompt-tokens 1024 --gen-tokens 1 --warmup on --preverified on`.
Turbo adds `--qfloat-min-n 0`. The two timed samples per build use the second
pass after an engine reset in fresh processes ordered baseline, candidate,
candidate, baseline. Page faults vary between runs. Weight residency is not
guaranteed. These are whole-prompt rates, excluding setup and digest time.

| Mode | Baseline tok/s | Candidate tok/s | Mean before → after |
|---|---:|---:|---:|
| Strict | 78.20, 82.59 | 83.78, 80.78 | 80.40 → 82.28 |
| Turbo | 134.32, 132.20 | 135.40, 136.62 | 133.26 → 136.01 |

The small differences overlap ordinary run variation. In an earlier sweep
with background compilation, strict averaged 79.06 → 77.67 tok/s. The final
sweep had 585–1,560 minor faults on the baseline strict passes and 2,053–4,411
on the candidate strict passes.

All passes had zero scalar fallbacks. BLAKE3 over all 248,320 FP32 logits
matched the corresponding baseline in each mode. Strict replay history is intact.

- Strict `e1f1199f4ccd79c95fea94c441bb0fc6f1eb400fffb973c6216951d50ce22963`
- Approximate turbo `f1bddb6da2645d52359dba280c8a7db7d2cb46951be8254d15e304e3d11754e5`

### MiniCPM5 Q4_K_M

Use the release server with `npu-device`, device prefill, context 4096,
ubatch 2048, speculation disabled, dual microbatch enabled and one sequence.
For each sample start a fresh server. Post 1,024 IDs (`1000 + i % 100` for
zero-based i) to `/completion` with temperature zero, `n_predict=128`,
`ignore_eos=true`, `return_tokens=true` and `cache_prompt=false`.
Check zero reused tokens and compare returned IDs before SIGTERM. Each
reported rate is a single cold request. Server startup and packing are excluded.

| Sessions and mode | Baseline tok/s | Candidate tok/s | Candidate YCOL tok/s | Hot slots per layer in the same order (of 161) |
|---|---:|---:|---:|---:|
| 3 strict | 437.18 | 733.86 | 828.81 | 97 / 100 / 97 |
| 3 W4A8 | 863.70 | 943.82 | 1,033.59 | 127 / 161 / 161 |
| 4 strict | 624.66 | 826.77 | 817.32 | 161 / 161 / 161 |
| 4 W4A8 | 1,038.55 | 1,027.88 | 822.85 | 161 / 161 / 161 |

All candidate runs matched 128/128 baseline IDs in the corresponding mode.
All servers exited cleanly and logged the release of their reserved DMA bytes.
The 7/10/10 W4A8 split removed the host bank in three sessions. All 6,380
expert executions used mapped weights. Slabs fell from 31 to 23 with YCOL
off, while DMA rose from 7,712.05 to 7,966.43 MiB to house more experts.
With four sessions W4A8 DMA fell from 8,000.06 to 7,902.45 MiB.
Native strict kept the original placement and needed four sessions for
full residency. Three-session runs encountered mapping failures on PD0.
YCOL remains opt-in. Neither the 100 tok/s strict Qwen4 goal nor the
1,250 tok/s MiniCPM5 goal was reached.

Use `OXE_NPU_FULL_HOT=0` for three sessions and `1` for four with sufficient
DMA budget. W4A8 is opt-in and lossy. Compare IDs within each mode only.
YCOL uses the existing opt-in switch on the candidate. Session placement,
mapped capacity and machine load affect these samples. Avoid attributing
a whole-request speed difference to the slab change alone.

### MiniCPM5 seven-lane Q2_K

Run `taskset -c 6 bash tools/oxe-superopt/q2k_pair.sh` on a quiet AArch64
Linux host with I8MM. The script compares the working tree with cc4c0a9e.
Pass another local git revision as the first argument to change the reference.
The comparison requires the same kernel ABI and assembly macros.

The fixture checks all one through seven lane outputs bitwise and checks that
inactive rows remain untouched. It then times three ABBA blocks of seven-lane
projection over 16,384 vocabulary rows of width 2,048. Each sample averages
12 calls. This measures the isolated hot vocabulary kernel. Use server runs
to measure total decode time, including target verification and draft acceptance.

### Hexagon v73 MoE traversal experiment

Build two skeletons in separate output directories. From the repository root
run `bash npu/oxn/dsp/build-open-llvm.sh --moe-linear --out target/column` and
`bash npu/oxn/dsp/build-open-llvm.sh --moe-2x2 --out target/paired`.
Select one directory at a time in the DSP runtime search path. Restart the
server between measurements. The second build visits adjacent columns of
two 64-row tiles together in the W4A8 MoE dot loop. It keeps the same
column-major output addresses and the two prebuilt bias tables per column.
Each dot still loads its activation through mxmem. No reduction in DRAM
traffic has been established.

Use the MiniCPM5 setup above with three sessions and YCOL. Repeat the
1,024-ID request twice per process, record the second request, and compare
128 IDs in each run. Run ABBA followed by BAAB. For a separate instrumented
run, set `OXE_PF_TRACE` to a writable file and pass that file to
`python3 tools/oxe-qualify/minicpm_trace.py`. MoE dot cycles include stalls.
Finite scans are included in the unpack time. Host waits overlap DSP work.
