# OXQ2H routed experts (100%-RAM-resident Nano-95B)

`OXQ2H` (`OXQ2H\0\0\x01`) is a Hadamard-rotated, dead-neuron-compacted, mixed-rate NEON `TBL` vector-quantized routed-expert pack for Mistral Nano-95B. It coexists with `.oxstq` (`OXSTQ1`/`OXSTQ2`) and plugs into `nemoexp::Engine::open_stq`, `:fast` sidecar discovery (`model.oxq2h` preferred over `model.oxstq`), and `OXE_NEMO_STQ_PATH`.

## Packing

```sh
# Beat-Q4 dual-tier OXQ2H-TITAN (top 14% Q4_HAD block-256 + bottom 86% OXVQ4-6 tbl4, ~19.99 GiB experts, ~22.70 GiB RSS)
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h /models/nano /models/nano/model.oxq2h titan

# Extra MemoryMax headroom (top 12% Q4_HAD + bottom 88% OXVQ4-6, ~19.44 GiB experts, ~22.15 GiB RSS)
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h /models/nano /models/nano/model.oxq2h titan-12

# Balanced VQ-only hybrid (~18.86 GiB experts, ~21.58 GiB total Yoga RSS with all_q4_head_q5 + FP8 KV)
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h /models/nano /models/nano/model.oxq2h hybrid

# Pure 1.75 bpw with zero 1.50b weak-language tail (~18.86 GiB experts)
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h /models/nano /models/nano/model.oxq2h pure-175

# Fastest Qualcomm Oryon tbl1/tbl2 hybrid (25% OXVQ2-4 / 75% OXVQ3-±4, ~18.86 GiB experts)
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h /models/nano /models/nano/model.oxq2h fast-hybrid

# Asymmetric W1/W2 rates or nemo_xray v1 profile
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h --w2-rate vq4_6 /models/nano /models/nano/model.oxq2h pure-200-vq2
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format oxq2h --xray-profile xray_profile.json /models/nano /models/nano/model.oxq2h
```

Add `--fast-codecs` with `--xray-profile` to map `High`/`SafeUnknown`/`ForeignSpecialist` to `OXVQ2-4` / `OXVQ3-±4` / `OXVQ4-6` instead of `OXVQ3-6` / `OXVQ4-±6` / `OXVQ4-6`.

## Binary format (`OXQ2H\0\0\x01`)

- Prefix (64 B): magic `OXQ2H\0\0\x01`, 32-byte `checkpoint_fingerprint`, `version_flags` (`0`), `expert_count`, `latent` (`768`), `hidden` (`4096`), `cb_bytes` (`832`), `reserved` (`0`).
- Codebooks (832 B): SoA `i8` (`[-127, 127]`) tables for rate IDs `0..=4` (`vq3_6`, `vq4_anti6`, `vq4_6`, `vq2_4`, pre-negated `vq3_anti4`).
- Directory (`48 B × expert_count`): `offset: u64`, `n_live_g: u16` (`n_live4 / 4`), `n_salient_g: u16` (dual-tier `Q4_HAD block-256` head groups; `0` for pure-VQ profiles, `> 0` requires `w1_rate_id == w2_rate_id == 2` so head and body share one `PreparedX`), `w1_rate_id: u8`, `w2_rate_id: u8`, `flags: u16`, `blake3: [u8; 32]`.
- Header digest (32 B): BLAKE3 over bytes `0..dir_end`, padded to 16-byte alignment before expert payloads.
- Expert blob (derived deterministically, `n_body_g = n_live_g - n_salient_g`): `w1_hi_sc` (`24 * n_salient_g` B, `[g][ch=0..3][r=0..4]` f16), `w2_hi_sc` (`24 * n_salient_g` B, `[c][blk=0..3]` f16), `w1_lo_sc` (`8 * n_body_g` B, f16), `w2_lo_sc` (`8 * n_body_g` B, f16), `w1_hi_pay` (`1536 * n_salient_g` B, `Q4_HAD` `u = q + 8`), `w1_lo_pay`, `w2_hi_pay` (`1536 * n_salient_g` B), `w2_lo_pay`.

Exact `±0.0` dead neurons (both `+0.0` and `-0.0` / MXFP4 E2M1 nibbles `0` and `8`) in `W1` rows or `W2` columns are stripped offline in lockstep so the handwritten ARM64 `.S` kernel (`crates/nemoexp/csrc/oxe_vq_arm64.S`) loops `0..n_live_g` with zero branches or masks.

## Measured Qualcomm Oryon silicon data (`2.96 GHz`, 8 cores)

Holdout `N(0,1)` SQNR (`1.2M` train / `153.6K` test, `i8` codebook + optimal `xy/yy` scale per 768 weights; baseline `OXSTQ2 2.0` fixed `rms/42` = `9.34 dB`, opt scale = `9.83 dB`):

| `rate_id` | Codec | Payload / Eff. bpw | `i8/768` SQNR | Shipped Kernel | `W1` 1T L2 (`us/exp`) | `W1` 8T DRAM (`GB/s`) |
|---:|---|---:|---:|---|---:|---:|
| 0 | `vq3_6` | `2.000 / 2.021` | `9.91 dB` | `tbl4` (A/B beats `tbl2×2`) | `86.1 us` (`tbl4` A/B) | `33.25 GB/s` (`tbl2×2` v2) |
| 1 | `vq4_anti6` | `1.750 / 1.771` | `8.73 dB` | `tbl4` (`0.87/cyc`) | `127.8 us` | `21.41 GB/s` |
| 2 | `vq4_6` | `1.500 / 1.521` | `7.33 dB` | `tbl4` (A/B beats `tbl2×2`) | `89.1 us` (`tbl4` A/B) | `22.08 GB/s` (`tbl2×2` v2) |
| 3 | `vq2_4` | `2.000 / 2.021` | `9.62 dB` | `tbl1` (`3.96/cyc`) | `42.7 us` | `67.95 GB/s` |
| 4 | `vq3_anti4` | `1.667 / 1.688` | `8.08 dB` | preneg `tbl2` (`3.95/cyc`) | `61.8 us` | `37.10 GB/s` |

Controlled isolated A/B on an 8-core Qualcomm Oryon host confirmed native `tbl4` beats `2×tbl2+sub+orr` for `vq4_6` (`89.1 us` / `6.62 GB/s` vs `94.4 us` / `6.25 GB/s`, 3 ops shorter) and `vq3_6` (`86.1 us` / `9.14 GB/s` vs `91.5 us`), so `oxe_vq_arm64.S` uses native `tbl4` for rate IDs `0`, `1`, and `2`.

## Runtime

When the anonymous `MADV_HUGEPAGE` arena covers `payload_bytes()`, `VqStore::ensure_full_resident` loads and BLAKE3-verifies every expert once into RAM (`oxq2h_full_resident=1`, `stq_misses=0` thereafter). Tighter budgets automatically fall back to the bounded CLOCK FIFO ring with per-miss verification.

Run with `OXE_NEMO_DENSE_QUANT=all_q4_head_q5` and `OXE_NEMO_KV_FP8=1` for the Yoga X Elite 32 GiB RAM-resident profiles (`2.41` GiB dense trunk + `0.05` GiB FP8 8K KV + `0.25` GiB scratch): `hybrid` / `fast-hybrid` / `pure-175` = `21.58 GiB` total RSS (`18.86` GiB experts), `qual` = `22.11 GiB` (`19.39` GiB experts), `titan-12` = `22.15 GiB` (`19.44` GiB experts), and `titan` (`14%`) = `22.70 GiB` (`19.99` GiB experts).
