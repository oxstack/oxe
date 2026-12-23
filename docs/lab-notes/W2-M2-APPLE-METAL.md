# Apple M4 Pro image, OXF-3 and decode experiments

Measured on Apple M4 Pro with 48 GiB unified memory, stacked on #664
(`865147e8`). These are opt-in engineering measurements. No release
or full-checkpoint image generation speed is inferred from the fixtures.

## Synthetic 1024 × 1024 image

One double block and one single block at Klein width 3072 with 24 heads,
512 text tokens of width 7680 and 4096 image tokens of width 128. One
Euler update feeds the full 33 spatial convolutions of the decoder.
The FP32 reference dequantizes the same synthetic Q8_0 block weights.
PSNR uses the peak absolute reference value and mean squared error on
unclipped floats. The isolated release run used eight CPU workers.

| Stage | CPU FP32 wall | Mixed Metal wall | PSNR |
| --- | ---: | ---: | ---: |
| DiT | 41.8818 s | 2.5346 s | 72.15 dB |
| VAE with each path's own latent | 18.0058 s | 4.1660 s | 67.75 dB RGB |
| Combined including update and layout conversion | 59.8901 s | 6.7030 s | 67.75 dB RGB |

Weight generation, model construction, text encoding and PNG encoding
are outside the timer. Projection calls include weight expansion, buffer
preparation, submission and readback. DiT still crosses the host at
projection boundaries. CPU post-quantization and middle attention surround
the resident VAE chains. GroupNorm, SiLU, convolution, shortcut, addition
and upsampling stay on device within a chain. The full decoder misses
the 0.35 s target. The combined fixture misses 6 s even with fewer blocks
and steps than a complete Klein checkpoint.

```sh
cargo test --release -p image-flow --features metal-fixtures --test metal_klein -- --ignored --nocapture
cargo test --release -p image-vae --lib metal_decode_parity -- --ignored --nocapture
```

## Verified MXFP4 panels

One 4096 × 16384 OXF-3 panel, verified once before timing. The baseline
calls the ordered Metal projection once per token. The batch path submits
one command per batch. Timings average two baseline and ten batch calls
after parity checks. They include binding the shared mapping and reading
the answer. GB/s counts the 17-byte blocks once per batch, excluding
sidecar and header. This is effective bandwidth, not a DRAM counter.

| M | Baseline ms | Batch ms | Batch GB/s | Batch TFLOP/s | CPU parity |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 7.760 | 1.097 | 32.49 | 0.122 | exact |
| 16 | 67.188 | 3.884 | 9.18 | 0.553 | 79.18 dB |
| 64 | 268.419 | 12.204 | 2.92 | 0.704 | 79.18 dB |

M=1 through 4 preserve four ordered FP32 sums. The explicit M=8 through
64 path uses FP16 operands and FP32 accumulation. It is approximate.
The existing single-vector API retains its ordered kernel. The batch
decode measurement falls short of 200 GB/s.

```sh
cargo test -p oxw --test oxf3 metal_ -- --ignored --nocapture
```

## Decode

One isolated ABBA sequence compared normal resource retention with
unretained command buffers for persistent buffers. Each arm repacked
weights into anonymous memory before timing to fit the available disk
budget. The benchmark-only loader change is excluded from the patch.
Both models still wait for the winner before the next dependent step.
The experiment changes command encoding overhead and does not use ICB.

| Model and metric | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Nanbeige Q6_K, 406-token CPU prefill tok/s | 173.26 | 168.88 | 164.73 | 149.79 |
| Nanbeige with Q4_K_M DFlash2, 64 decode tok/s | 40.64 | 40.61 | 40.25 | 40.56 |
| MiniCPM5 Q4_K_M, 512-token resident prefill ms | 662.69 | 662.05 | 663.27 | 665.88 |
| MiniCPM5, 128 greedy decode tok/s | 76.04 | 76.33 | 77.09 | 75.53 |

Nanbeige averaged 40.60 → 40.43 tok/s and the change was removed.
MiniCPM5 averaged 75.79 → 76.71 tok/s. The sample is small and
`OXE_MINI_METAL_UNRETAINED=on` remains experimental. The MiniCPM5
driver uses `--profile128` with Metal decode and verify enabled.
All four trajectories matched within each model. SHA-256 over
little-endian u32 IDs was identical in every arm.

- Nanbeige, 65 IDs including the anchor, `058f21df53d9d09a9de2b41585538e06f9584156130ab4a32249067ab529b5fc`
- MiniCPM5, 128 decode IDs, `380ab0348d873e8e4a0c0f9cbb7ce6cd30206f555f457412f3f89240c03adb0e`

Separate runs under `leaks --atExit` reported zero leaked bytes for
the combined image fixture, image kernels, OXF-3 panels and both decode
probes. These observations cover the tested executions only.
