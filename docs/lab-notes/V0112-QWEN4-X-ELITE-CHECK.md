# Qwen4-35B-A3B + DFlash2 single-pass check on Snapdragon X Elite (`v0.11.1` vs `v0.11.2`)

This receipt documents the single-pass real-world server check comparing installed `v0.11.1` (`9d59dbcf`) against the `v0.11.2` engine (`4fd26199`) on Snapdragon X Elite (32 GiB). It is a single-pass check (not a multi-round ABBA sweep) verifying that Track A (`#823`) fixes the 32 GiB `OXN_W4A8_MOE=1` zero-admission fallback cliff and standalone Hexagon DSP auto-probe on X Elite without regressing real 65K `DFlash2-BF16` serving.

## Setup

- **Hardware:** Snapdragon X Elite (`qcom,x1e80100`, 12 Oryon cores, 32 GiB RAM, Hexagon v73 CDSP), Linux AArch64, AC power, `performance` power profile.
- **Model & drafter:** `Qwen4-35B-A3B-UD-Q4_K_S` (2-shard GGUF) + `Qwen4-35B-A3B-DFlash2-BF16.gguf` (`--spec-draft-n-max 7`).
- **Common launch flags:** `--engine qwen4 --ctx-size 65536 --ubatch-size 2048 --oxe-npu-prefill device --ctx-checkpoints 8 --session-ram-bytes 0 --prefix-cache off --no-idle-reprefill`, with `OXE_QWEN4_NVME_KV=on`, `OXE_QWEN4_NVME_KV_CACHE_MB=64`, `OXN_ATTENDED=1`.
- **Binaries & DSP path:**
  - `v0.11.1`: installed release binary with `ADSP_LIBRARY_PATH` pointing at the bundled `v0.11.1` `liboxn_skel_v73.so` (`caps=0xffffffff`) to match `oxe serve`.
  - `v0.11.2` (`4fd26199`): offline release build (`cargo build --locked --offline --release -p server --bin oxe-server --features flash-npu,npu-device`), launched **without** manual `ADSP_LIBRARY_PATH`; standalone auto-probe discovered and loaded `caps=0xffffffff`.
- **Prompts & sampling:** `docs/CPU-TARGET-AND-PLACEMENT.md` + `docs/ENVIRONMENT.md` tokenized without special tokens and truncated to fit the suffix `\nWrite a concise technical summary of the architecture and key environment flags above, including bullet points.\nSummary:\n`, producing exact prompt lengths of `4,096` and `10,357` tokens. Requests used `temperature=0`, `seed=1234`, `ignore_eos=true`, `cache_prompt=false`, `speculative=true`, with `n_predict=128` for the main sweep and `n_predict=16` for the `OXN_W4A8_MOE=1` fallback check.
- **Cache state:** `--prefix-cache off` and `cache_prompt=false` (every request evaluated the full prompt with zero prefix reuse). Background expert prewarm was left at its default (enabled): `4k_strict_cold` ran immediately after `/health` while background prewarm was filling the 17 GiB expert arena (`38.73 s` on `v0.11.1`, `34.80 s` on `v0.11.2`), and subsequent warm runs ran after prewarm completed (`238/256` resident on `v0.11.1`, `249/256` resident on `v0.11.2`). System swap was active on the desktop host (measured per-request `VmSwap` is reported below).

## Main 65K + DFlash2 sweep (`n_predict=128`)

| Case | `v0.11.1` prefill | `v0.11.2` prefill | Prefill delta | `v0.11.1` decode | `v0.11.2` decode | `v0.11.2` HWM / VmSwap |
|---|---:|---:|---:|---:|---:|---|
| 4K `:strict` cold *(during prewarm)* | 120.4 tok/s (34.03 s) | 155.5 tok/s (26.34 s) | +29.2% | 10.0 tok/s | 9.3 tok/s | 20.02 GiB / 0.5 MiB |
| 4K `:strict` warm | 322.0 tok/s (12.72 s) | 335.3 tok/s (12.22 s) | +4.1% | 70.3 tok/s | 73.9 tok/s | 20.39 GiB / 1.4 MiB |
| 4K `:fast` warm | 323.2 tok/s (12.67 s) | 338.2 tok/s (12.11 s) | +4.6% | 29.4 tok/s | 30.5 tok/s | 20.42 GiB / 2.1 MiB |
| 4K `:turbo` warm | 319.4 tok/s (12.82 s) | 342.6 tok/s (11.96 s) | +7.3% | 12.2 tok/s | 16.0 tok/s | 20.48 GiB / 1.1 MiB |
| 10K `:strict` warm | 260.3 tok/s (39.78 s) | 263.7 tok/s (39.28 s) | +1.3% | 59.8 tok/s | 61.7 tok/s | 20.85 GiB / 10.4 MiB |
| 10K `:fast` warm | 246.7 tok/s (41.99 s) | 270.1 tok/s (38.35 s) | +9.5% | 20.7 tok/s | 44.4 tok/s | 20.85 GiB / 68.3 MiB |

With `DFlash2-BF16` enabled, default `:strict` delivered the highest decode throughput (`61.7–73.9 tok/s`), whereas relaxed `:fast` and `:turbo` reduced DFlash2 draft acceptance (`16.0–44.4 tok/s`) because relaxed expert routing shifts target logits away from the exact target model.

## Explicit `OXN_W4A8_MOE=1` zero-admission fallback check (`4,096` tokens, `:strict`, `n_predict=16`)

| Binary | Residency / MoE placement | 4K cold prefill | 4K warm prefill | Peak HWM |
|---|---|---:|---:|---:|
| `v0.11.1` | `w4a8_layers=0/40`, `hot_rpcmem=0/layer`, `cpu_tail_layers=40` | 69.3 tok/s | 128.5 tok/s | 20.92 GiB |
| `v0.11.2` (`4fd26199`) | `w4a8_layers=0/40`, `w4a8_moe=0`, `hot_rpcmem=12/layer`, `cpu_tail_layers=0` | 149.8 tok/s (**2.16×**) | 357.6 tok/s (**2.78×**) | 20.29 GiB |

## Correctness scope

- Greedy output prefixes (first 60 characters) matched identically between `v0.11.1` and `v0.11.2` on `4k_strict_cold`, `4k_strict_warm`, `4k_fast_warm`, `10k_strict_warm`, and `10k_fast_warm`.
- This check did not capture full-vocabulary logit digests or run multi-round ABBA repeats; full strict greedy parity (`384/384` tokens across strict and fallback paths, `0 B` swap) is verified in [V012-MOE-TRACK-A-X-PLUS.md](V012-MOE-TRACK-A-X-PLUS.md).
