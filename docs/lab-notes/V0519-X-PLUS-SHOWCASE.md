# v0.5.19 showcase on Snapdragon X Plus 8c (X1P42100)

14 December 2026 · Measured on PR #93 (`dffe69b` for MiniCPM5 and Qwen4, `cda5b53` for Nanbeige, merged to `main` at `6772a4b`) · [Raw timings, hashes and checks](V0519-X-PLUS-SHOWCASE.json)

**Strict matched plain on 19/19 requests (100%).** Qwen4 also matched across ubatch sizes (`2048` vs `4096`, `1/1`), and all `3/3` `:turbo` → `strict` KV taint-isolation checks passed. Every process ran serially under `systemd-run --user --scope -p MemorySwapMax=0` with `oxe.service` stopped and zero swap. Prompts came byte-for-byte from `git show v0.5.18:crates/server/src/workspace_sam.rs` (`temperature=0`, `enable_thinking=false`).

## Whole-prompt prefill (uncached, `cached=0` or template prefix only)

| Model | Ubatch | Input | Plain | Strict | `:fast` | `:turbo` | Strict s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 W8 | 4096 | 2,129 | 615.5 | **636.7** | 659.9 | **676.1** | 3.344 |
| MiniCPM5 W8 | 4096 | 4,064 | 490.8 | **502.5** | 508.7 | **510.9** | 8.087 |
| MiniCPM5 W4A8 (`OXN_W4A8_MOE=auto`) | 4096 | 2,129 | — | **654.7** cold / **744.1** repeat | — | — | 3.252 / 2.861 |
| MiniCPM5 W4A8 (`OXN_W4A8_MOE=auto`) | 4096 | 4,064 | — | **442.7** cold | — | — | 9.180 |
| Qwen4 W8 (`231/256` partial R4) | 2048 | 5,548 | 201.9 | **224.1** | 213.7 | **242.5** | 24.701 |
| Qwen4 W8 (`231/256` partial R4) | 4096 | 5,548 | — | **183.7** | — | — | 30.130 |
| Nanbeige4.3-3B `Q6_K` | 4096 | 2,414 | 373.6 | **375.6** | **393.6** | 368.5 | 6.427 |

Qwen4 plain (`ub=2048`) and strict (`ub=2048` and `ub=4096`) produced identical assistant SHA-256 `7d188d1ec11c2df6`, also matching the Snapdragon X Elite 12c (`X1E80100`) strict sweep byte for byte.

## Decode (`tok/s`)

### MiniCPM5-15B-A2.5B · `Q4_K_M` + `DSpark` · ubatch 4096

| Request | Input | Cached | Output | Plain | Strict | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K summary | 2,129 | 0 | 64 | 44.9 | 43.0 | 43.8 | 53.1 |
| 4K methods | 4,064 | 0 | 64 | 48.6 | 43.0 | 38.5 | 22.4 |
| Prose | 32 | 0 | 128 | 60.3 | **66.4** | **76.3** | 71.8 |
| Rust LRU | 44 | 0 | 160 | 60.0 | **70.4** | 76.3 | **87.2** |
| Cold edit | 983 | 0 | 192 | 52.0 | **70.5** | **123.5** | 72.2 |
| Warm edit | 983 | 983 | 192 | 52.0 | **176.7** | 156.3 | 128.6 |

### Qwen4-35B-A3B · `UD-Q4_K_S` + `DFlash2-BF16` · ubatch 2048

| Request | Input | Cached | Output | Plain | Strict | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6K summary | 5,548 | 13 | 64 | 19.4 | 11.8 | 17.6 | 20.1 |
| 6K follow-up | 5,639 | 5,611 | 64 | 23.9 | **25.7** | 14.7 | 21.9 |
| Prose | 44 | 0 | 128 | 27.5 | **30.1** | 34.8 | **47.5** |
| Rust LRU | 53 | 13 | 160 | 27.8 | 26.0 | **35.5** | 31.9 |
| Cold edit | 985 | 13 | 192 | 27.8 | **48.5** | **74.0** | 73.1 |
| Warm edit | 985 | 985 | 192 | 27.8 | **112.1** | 93.6 | 39.7 |

### Nanbeige4.3-3B · `Q6_K` + `Dflash2-Q4_K_M` · ubatch 4096

| Request | Input | Cached | Output | Plain | Strict | `:fast` | `:turbo` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K summary | 2,414 | 0 | 64 | 14.4 | **25.2** | 17.1 | 13.3 |
| 2K follow-up | 2,510 | 2,477 | 64 | 14.3 | **24.3** | 5.1 | 11.0 |
| Prose | 54 | 0 | 128 | 17.2 | **29.1** | 16.9 | 18.8 |
| Rust LRU | 65 | 0 | 160 | 15.6 | **25.2** | 19.2 | 19.8 |
| Cold edit | 1,066 | 0 | 192 | 15.4 | **46.0** | 35.1 | 37.7 |
| Warm edit | 1,066 | 1,066 | 192 | 15.4 | **66.8** | **94.0** | **79.7** |

## Parity, memory, HTTP overhead and idle CPU

| Process | Strict parity | Isolation (`:turbo`→`strict`) | Peak `VmHWM` | Median HTTP ovh | Idle CPU (3s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 W8 (`DSpark`) | **7/7** | **PASS** | 12.08 GiB | 1.68 ms | **0.000%** |
| MiniCPM5 W4A8 (`OXN_W4A8_MOE=auto`) | — | — | 11.66 GiB | — | — |
| Qwen4 (`DFlash2`, `ub=2048`) | **6/6** | **PASS** | 19.82 GiB | 1.50 ms | 0.667% |
| Qwen4 (`DFlash2`, `ub=4096`) | **1/1** (vs `ub=2048` plain) | — | 19.22 GiB | — | — |
| Nanbeige (`DFlash2`) | **6/6** | **PASS** | 7.23 GiB | 2.31 ms | **0.000%** |
