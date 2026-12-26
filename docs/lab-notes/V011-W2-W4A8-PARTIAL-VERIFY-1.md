# W2.2 · Qwen4 partial W4A8 and grouped verify

## Admission

With `OXN_W4A8_MOE=on`, reserve native CPU residency first. Allocate whole
mirrors in layer order within each DSP session. Keep at least 64 experts
per admitted layer and one spare mapping per session. Skip unsupported
layouts and sessions under pressure. A rejected layer runs native CPU MoE.
The graph cache key includes the routed layer mask. Status counts prepared
layers, independent of which experts a request actually hits. Strict
requests and prompt prefill keep the strict schedule.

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
