# M4 Pro Qwen3 encoder performance

15 December 2026 · lossless Apple Silicon scheduling change · [baseline](https://github.com/oxstack/oxe/commit/bbdb118e738453710ca265f187de19c00cb30c8d) · [samples, peak RSS and hashes](V072-M4-ENCODER.json)

The default Ideogram 4.6 fast encoder takes **24.3% less time for the first block at 1024 tokens** on a 12-core M4 Pro. Peak process RSS fell by 174.5 MiB. This test covers one real transformer block. It does not establish whole-prompt or image-generation latency.

| Tokens | Baseline ms | New ms | Time saved | Peak RSS MiB, before → after |
|---:|---:|---:|---:|---:|
| 8 | 8.70 | 6.68 | 23.2% | 501 → 397 |
| 32 | 12.54 | 9.57 | 23.7% | 507 → 404 |
| 128 | 28.77 | 21.18 | 26.4% | 539 → 433 |
| 257 | 54.57 | 44.21 | 19.0% | 560 → 451 |
| 512 | 105.71 | 81.84 | 22.6% | 627 → 509 |
| 1024 | 230.75 | 174.72 | 24.3% | 792 → 618 |
| 2048 | 582.39 | 447.78 | 23.1% | 1022 → 837 |

## What changed

- The approximate CPU stream packs a shared activation once for Q/K/V and once for gate/up. Workers claim 64 output channels at a time and reuse their scratch. This lets the worker with the shared SME unit do more panels while other cores use SMMLA. The only output lock covers copying completed columns.
- The grouped attention kernel specializes four query heads per KV head at width 128. This also applies to strict and Klein text attention. It preserves the reduction tree and checks against the scalar reference including entirely masked input. Strict linear arithmetic stays unchanged.
- Neither change requires a flag. Linux and device backends retain their projection schedules. At eight threads and 1024 tokens the panel change alone reduced block time from 219.66 to 179.53 ms. A separate combined run went from 220.49 to 169.13 ms.

## Measurement

Use the first language block and the first 1024 embeddings of [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b). Read BF16 weights from shard one, with byte ranges 14184–8402791 and 1244673896–1630566759 inclusive for embeddings and block zero respectively. Use the Ideogram encoder configuration, tap 1, token ID i modulo 1024, all tokens visible under the causal mask. We timed Encoder::encode with CpuAuto, including weight packing, attention and residuals. Input is a deterministic sequence of IDs, without tokenization. The 48 GiB Mac ran macOS 27.2.1 and Rust 1.100.1 release builds with LTO and debug info disabled and eight codegen units.

The table uses the service's 12 threads. Each length ran in four fresh processes in baseline, candidate, candidate, baseline order. Discard the first of five passes per process. Report median time over eight remaining passes per arm and maximum process RSS including the fixture. SHA-256 of the complete final tap in each process matched across all four processes for every length. The JSON also includes the eight-thread trials. The series named prod tests panels alone, both adds the attention change and final12 uses the service thread count.
