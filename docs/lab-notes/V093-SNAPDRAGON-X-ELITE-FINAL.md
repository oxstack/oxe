# v0.9.3 preview · Snapdragon X Elite

## Mistral NemoChonk-Nano-95B-A7B-Preview

Yoga, 12 cores, 32 GiB, Linux, Hexagon v73 HMX, build [3de2443f](https://github.com/oxstack/oxe/commit/3de2443f60296ccb3a568f3b7e40b4d95ad5e1c5). The session recorded 0 kB swap, no CMA leak and no reboots. Rates are tokens per second. A dash means the run summary supplied no rate.

| Workload | `:strict` MXFP4 | `:fast` OXSTQ2-2.5 | Checkpoint-exact bf16 dense control |
|---|---:|---:|---:|
| 4K prefill · HMX | 146.47 | — | 77.65 |
| Prose | 21.57 | 20.88 (−3.19%) | 7.60 |
| Rust code | 13.46 | **21.00 (+55.96%)** | — |
| Prose · MTP-3 | 17.98 | — | — |
| Warm edit · SAM-24 | 35.31 | **47.23 (+33.77%)** | 12.08 |
| Peak RSS | 19.74 GiB | **15.02 GiB (−4.72 GiB)** | 19.66 GiB |

Both main runs used `OXE_NEMO_DENSE_QUANT=q45_had`. The control kept dense weights at `OXE_NEMO_DENSE_QUANT=bf16`. The percentages are reported changes against strict, with rates rounded for display. All nine fast requests together recorded **zero warm SSD expert misses**.

Speculative decoding achieved **100% parity** within each tested mode. This check does not establish identical outputs across expert quantizations. STQ-Trellis is a standard opt-in choice. Prose slowed by 3.19%, so the run falls short of the ≥30% speedup required across target workloads to change the lossless `:strict` default.

## Automatic Linux transparent huge page recovery

On the fragmented, long-running Yoga, Qwen4 recovered huge pages without root or a reboot. Wave E66 (`3de2443f`) collapsed populated expert spans after preload. [Wave E67A](https://github.com/oxstack/oxe/commit/816059707272c250653492d8de9f398cc14ce604) retried failed windows one 2 MiB page at a time and continued scanning.

| Qwen4 | Collapse off | E66 | E67A · pass 3, 256/256 experts |
|---|---:|---:|---:|
| THP coverage | 69.89% | 77.57% | 90.11% |
| Cold edit (tok/s) | 81.01 | — | 92.59 (+14.3%) |
| Warm edit (tok/s) | 84.81 | — | 104.19 (+22.9%) |
| Sampled prose (tok/s) | 32.58 | — | 36.36 (+11.6%) |

Pass 2 reached 98.65% coverage. Pass 3 logged 15714/17772 MiB collapsed in 678 ms. The collapse counter and coverage are separate measurements. The Nemo anonymous-memory control logged `nemo-thp: collapsed 1280/1376 MiB in 1 ms`.

E67A reached 371.77 tok/s for 4K HMX prefill and 40.34 tok/s for Rust at 21.45 GiB peak RSS. **288/288 historical v0.9.1 output token IDs matched** with 0 kB server swap and no CMA leak.

## Snapdragon X tuning

- Qwen4 defaults to (8,8,8) on the 12-core X Elite (#470). On the 8-core X Plus (`oscar-mini`), (6,6,6) raised 4K HMX prefill from 139.62 to 202.58 tok/s (+45.1%) and cut wall time by 17.5% across five workloads (#472).
- Qwen4 `:fast` keeps fully resident experts in auto mode. Use `OXE_QWEN4_STQ=auto|on|off` to select the policy (#476).
- Hexagon v73 DSP inspection found zero HVX instructions across 118 T0 symbols (#467, #468, #471).
