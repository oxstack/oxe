# v0.9.3 preview · Snapdragon X Elite

## Mistral NemoChonk-Nano-95B-A7B-Preview

Yoga, 12 cores, 32 GiB, Linux, Hexagon v73 HMX, build [3de2443f](https://github.com/oxstack/oxe/commit/3de2443f60296ccb3a568f3b7e40b4d95ad5e1c5). The session recorded 0 kB swap, no CMA leak and no reboots. Rates are tokens per second. A dash means the run summary supplied no rate.

| Workload | Prompt → output | `:strict` MXFP4 | `:fast` OXSTQ2-2.5 | Checkpoint-exact bf16 dense control |
|---|---|---:|---:|---:|
| 4K prefill · HMX | 4,096 → 16 | 146.47 | — | 77.65 |
| Prose | 35 → 128 | 21.57 | 20.88 (−3.19%) | 7.60 |
| Rust code | 75 → 128 | 13.46 | **21.00 (+55.96%)** | — |
| Prose · MTP-3 | 35 → 128 | 17.98 | — | — |
| Warm edit · SAM-24 | 260 → 128 | 35.31 | **47.23 (+33.77%)** | 12.08 |
| Peak RSS | max across runs | 19.74 GiB | **15.02 GiB (−4.72 GiB)** | 19.66 GiB |

### Nemo workload protocol and cache state

- **Context & launch:** Default `8,192`-token context, `--flash-hotset off`, `OXE_NEMO_HMX_PREFILL=1`, `OXE_NEMO_PREFILL_BATCH=4096`, `OXE_NEMO_PACK_CACHE` enabled, `OXE_NEMO_ATTN_PREFETCH=off`, and `OXE_THP_COLLAPSE=auto`. Both main runs used `OXE_NEMO_DENSE_QUANT=q45_had`; the dense control kept `OXE_NEMO_DENSE_QUANT=bf16`.
- **Passes & cache reuse:** Three timed passes per workload (one pass for the bf16 control), each excluding one warmup pass in a fresh process. Every request ran greedy decoding with `cache_prompt` disabled (**0 reused KV tokens**); "warm" refers to the warmed expert cache and repeated prompt suffix for SAM-24 copy matching (`260 → 128`).
- **Per-workload peak RSS:** Compact `:strict` peaked at `10.38 GiB` (4K HMX), `19.63 GiB` (Prose), `19.72 GiB` (Rust), `19.74 GiB` (Prose MTP-3), and `13.58 GiB` (SAM-24). `:fast` (`OXSTQ2-2.5`) peaked at `12.44 GiB` (Prose, 4,813 experts), `15.02 GiB` (Rust, 6,143 experts), and `11.82 GiB` (SAM-24, 4,224 experts), with **zero warm SSD expert misses across all nine fast requests** (`0` on every pass). The bf16 control peaked at `15.32 GiB` (4K HMX), `19.66 GiB` (Prose), and `13.18 GiB` (SAM-24).
- **Parity:** Speculative decoding matched plain decoding on every token ID and content hash within each tested mode (`3/3` compact MTP-3, `3/3` compact SAM-24, `3/3` fast SAM-24, `1/1` bf16 SAM-24); each 4K HMX pass also reproduced its own mode's 16 warmup tokens. This check does not establish identical outputs across expert quantizations. STQ-Trellis is a standard opt-in choice: prose slowed by 3.19%, below the ≥30% speedup required across target workloads to change the lossless `:strict` default.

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

- Qwen4 defaults to (8,8,8) on the 12-core X Elite (#470). On the 8-core X Plus (`snapdragon-x-plus`), (6,6,6) raised 4K HMX prefill from 139.62 to 202.58 tok/s (+45.1%) and cut wall time by 17.5% across five workloads (#472).
- Qwen4 `:fast` keeps fully resident experts in auto mode. Use `OXE_QWEN4_STQ=auto|on|off` to select the policy (#476).
- Hexagon v73 DSP inspection found zero HVX instructions across 118 T0 symbols (#467, #468, #471).
