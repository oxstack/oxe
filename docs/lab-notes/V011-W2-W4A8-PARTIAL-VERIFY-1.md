# W2.2 · Qwen4 partial W4A8 and grouped verify

## Admission

With `OXN_W4A8_MOE=on`, reserve native CPU residency first. Allocate whole
mirrors in layer order within each DSP session. Keep at least 64 experts
per admitted layer and one spare mapping per session. Skip unsupported
layouts and sessions under pressure. A rejected layer runs native CPU MoE.
The graph cache key includes the routed layer mask. Status shows both
prepared layers (`throughput.silicon`) and those that actually ran W4A8
since load (`throughput.runtime.moe`). Strict requests and prompt prefill
keep the strict schedule.

## Numerical gate on Snapdragon X Plus

`cargo run --release -p oxn --example moe_grouped -- "$SHARD"` runs the
emulator. Add `--features device` before `--` with the matching private
v73 skeleton for the DSP. The probe reads eight experts from Qwen4-35B-A3B
UD-Q4_K_S. Each gets the same eight seeded synthetic FP16 rows, padded to
32. The reference uses FP32 dot products on independently dequantized
Q4_K gate/up and Q5_K down weights, with SiLU between projections.

Kind 8 retains the affine Q4_K grid in groups of 32 and fits Q5_K down
weights in groups of 16. HVX applies signed fixed-point scales and offsets
before one HMX weight pass. Each mirrored expert takes 2,121,728 bytes.
Using groups of 32 throughout failed the worst-row gate at 0.996860672.

| DSP output | Minimum cosine per expert | Worst row | Max absolute error | Median µs |
| --- | ---: | ---: | ---: | ---: |
| Coarse FFN | 0.965647586 | 0.948444963 | 2.799834728 | 115.26 |
| Grouped gate | 0.999866294 | 0.999817312 | 0.255146265 | 101.795 |
| Grouped FFN | 0.997896450 | 0.997579326 | 0.589381218 | 153.855 |

All 64 grouped FFN rows passed 0.997. Maximum absolute error divided by
the reference peak per expert reached 7.068% against a 10% lab limit.
The emulator's worst FFN row was 0.997569974. Latencies are medians of
eight per-expert medians, each from 21 synchronous calls after one warmup.
The coarse run is a kernel control only. No coarse verify was enabled.

## Qualification policy

`OXE_QWEN4_VERIFY_HMX=grouped` requires an enabled W4A8 mirror, capability
word two bit 5, relaxed verify with `npu_verify=true`, and at least four
rows. Only resident experts can enter the mirror. Strict verify is disabled
for this kernel. Neither `auto` nor `on` selects kind 8. Keep verify HMX
off by default on Snapdragon X Plus. Snapdragon X Elite needs independent
committed throughput and strict parity measurements before promotion.

## Server on Snapdragon X Plus

Private v73 builds based on `b0076ba9` before the telemetry integration,
four DSP sessions, six CPU threads, 2048 context,
512 ubatch, DFlash2 BF16 depth 7, greedy, no prompt reuse. Each fresh
server used the 61-token `tools/bench/v011_qual.py` prompt and generated
32 tokens per request. Production admission preserves all 256 native
slots before mirroring. To exercise the surplus on this desktop, the
candidate used the existing `T2B_BENCH=6` ceiling. All runs had 86 native
slots per layer. The expert limits were 6215 MiB for the baseline and
zero case, 7168 MiB for partial and grouped. Swap was disabled for each
isolated server. Another build was active on the shared machine.

Each process ran plain strict, speculative strict, three fast requests,
then speculative strict again. Values are median committed decode tok/s.

| Build / verify | Prepared | CPU tail | Plain | Strict | Fast |
| --- | ---: | ---: | ---: | ---: | ---: |
| b0076ba9 / off | 0 | 40 | 7.766 | 13.830 | 12.723 |
| Candidate / off | 0 | 40 | 7.653 | 17.332 | 17.066 |
| Candidate / off × 2 | 7 | 33 | 8.035 | 16.499 | 16.608 |
| Candidate / grouped × 2 | 4 | 36 | 7.617 | 13.679 | 13.858 |

All 18 strict responses matched exactly, including after fast requests.
For every 32 × 248320 FP32 logit trace, `OXE_TRIPLE_AUDIT=1` gave SHA-256
`307a3b78c4863b6c06e603fa24685ec66b3affe53b1c8b0ee7fd965c00cd9204`.
Adaptive draft sizing produced zero and 20 routed calls in the two grouped
runs. These medians describe the workload and cannot establish kernel speed.

To exercise the kernel, set `OXE_DFLASH2_CONF_THRESH=0.001` on both sides
and run off, grouped, grouped, off. Each process ran fast twice then
strict. Both grouped processes dispatched 56 MoE calls at widths 4 and 6,
with 792 expert submissions, 599 hot hits and zero retries or failures
per process.

| Verify | Committed fast tok/s in run order | Median | Draft tokens accepted |
| --- | --- | ---: | ---: |
| Off | 13.80, 23.59, 8.60, 22.12 | 17.960 | 96/128 |
| Grouped | 8.44, 11.46, 8.78, 11.38 | 10.080 | 92/136 |

**Performance gate failed.** Median throughput fell 43.87%. All four
grouped fast completions differed from the off token sequence. All four
following strict completions matched the same strict trace above. This
measures the entire verify split, including dense offload and first-touch
packing. It does not isolate HVX cost or establish general logit fidelity
for relaxed requests.
