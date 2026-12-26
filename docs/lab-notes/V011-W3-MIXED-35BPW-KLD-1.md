# W3.2 · KL-calibrated mixed rates

## Packing for a 32 GiB host

```sh
oxe pack-fitq2 model.safetensors --out packed --target-bpw 3.25
oxe pack-fitq2 model.safetensors --out resident --profile resident-32g-3.5
qwen4-stq-pack model.gguf model.oxqstq --target-bpw 3.5
```

FITQ2 accepts a 3.0–3.5 bpw whole-payload target. The `resident-32g-3` and
`resident-32g-3.5` presets budget the routed bank separately and use Fq6 for
eligible fixed projections. For 40 × 256 experts with three 2048 × 512
matrices each, the routed limits are **12,079,595,520** and **14,092,861,440**
bytes (11.25 and 13.125 GiB). Both include scales and rotations. Add the fixed
payload, shard overhead, KV, staging and workspace when sizing the host.
These are calculated limits. Full-model residency and generation quality
have not been measured.

The signed FITQ2 manifest records the cap and actual bytes under `meta.rco`.
Sum `tensors[*].bytes` there, including each input sign table once, to recover
`payload_bytes`. The sum excludes file headers and padding. The rate is
eight times that sum divided by the original value count. The routed presets
also report `budgeted_bpw` and `fixed_bytes`. Admission counts scales and
rotations as fixed even for streamed experts. Each packed tensor reports its
actual output rotation, KL sum, signal energy, squared error and SQNR.
Pool energies before taking 10 log10(signal/error). Exact copies contribute
bytes and no distortion.

## Allocation

Score rotated one-hot projections by KL(source ‖ decoded) in nats, using
16 outputs for FITQ and four for STQ. Rank by the number of outputs times
summed KL plus half the squared error, retaining sensitivity to shifts shared
by all logits. FITQ uses the optional Hessian diagonal, attention/shared
and edge-layer weights, the existing six codes and 128-row output rotations
where aligned. Small plans use the exact knapsack frontier. Large expert
banks use a bounded queue of gains per byte.

STQ probes complete rows from 1/128 of each gate, up and down matrix.
Promotions require lower KL and no increase in squared error. The cap covers
the complete indexed OXQSTQ2 file including scales, index and checksum.
Positional `3.5` selects uniform nominal 3.5, which costs 3.625 bpw with
scales. The existing profile and `--target-gb` path retains its bucket rules.
STQ remains confined to approximate fast decode.

## Equal-byte results

| Synthetic fixture | Allocation | Bytes | Mean KL ↓ | SQNR dB ↑ |
| --- | --- | ---: | ---: | ---: |
| FITQ2 | Uniform Fq3 | 6,672 | 0.01182663 | 16.127 |
| FITQ2 | KL mixed | 6,672 | 0.00507932 | 21.540 |
| STQ2 | Uniform 3.0 | 9,830,488 | 0.00043130 | 14.923 |
| STQ2 | KL mixed | 9,830,488 | 0.00032235 | 16.203 |
| STQ2 | Uniform 2.5 | 8,257,624 | 0.00115440 | 10.665 |
| STQ2 | Legacy keep_mass | 8,257,624 | 0.00111719 | 10.802 |
| STQ2 | KL mixed | 8,257,624 | 0.00039342 | 15.372 |

Compare within each byte group. FITQ uses eight 16 × 128 matrices and 64
held-out dense inputs after inverse rotation (seed 8321). STQ uses eight
expert gains and independent calibration and evaluation rows (seed 7331).
Its byte counts use full record geometry and the same eight-entry index
for every allocation. The legacy survey fixture demotes three of five
High entries. All measurements are projection proxies.

```sh
cargo test --locked -p fitq --test mixed -- --nocapture
cargo test --locked -p qwen4exp --lib stq::calibration -- --nocapture
cargo test --locked -p qwen4exp --features npu-prefill --lib resident_rco_views
```
