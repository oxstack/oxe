# Klein 1024² on Apple M4 Pro

Use `OXE_KLEIN_METAL=resident` for opt-in fast or turbo generation with
Klein 4B, Q8_0 block weights, 512 text tokens and 4096 image tokens.
Disable NPU options. The existing value `1` selects the W2 path.
Strict generation is unchanged.

## Scope

All measurements use deterministic synthetic weights on Apple M4 Pro
with 48 GiB of unified memory. They measure physical Metal execution.
They exclude file mapping, text encoding and PNG encoding. They do not
establish trained checkpoint quality or request latency.

The image Metal bridge lives in `crates/gpu`. The DiT graph uses one
command buffer per step. It retains text and image residuals in FP32
and uses FP16 matrix operands with FP32 accumulation. Each SIMD group
reduces an 8-query tile against successive 8-key tiles with online
softmax. No score matrix is allocated. Time conditioning, the Euler
update and the latent layout conversion run on the CPU. The graph
lifetime spans one sampling request. Model construction is outside
the DiT timer for both arms.

The VAE plan includes the post-quant projection, middle attention
over 16384 positions with a single 512-channel head, all upsampling
levels and the RGB projection. Winograd transforms use stripes of
4096 tiles and two reusable 64 MiB buffers. The inverse transform
adds bias and the residual before writing FP16. The last three-channel
convolution uses the existing halo kernel. The decoder timer includes
input unpacking, readback and output conversion to planar RGB.

## Four-step DiT

A is the W2 projection path. B is the resident graph. Each arm starts
from the same input, uses the four-step Flux2 sigma schedule and runs
five double and twenty single blocks per step. Both models are built
before timing. W2 expands and uploads each projection within the timed
forward. B reuses the parameters converted at construction. The step
times cover the forward call. Four-step wall time includes Euler updates.

| Arm | Step 1 ms | Step 2 ms | Step 3 ms | Step 4 ms | Total s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 29373.279 | 29397.505 | 28936.668 | 29160.398 | 116.86828 |
| B1 | 7818.515 | 7818.750 | 7872.652 | 7874.817 | 31.38510 |
| B2 | 8014.904 | 7965.720 | 7990.932 | 8034.455 | 32.00634 |
| A2 | 29581.415 | 29925.670 | 29377.640 | 29499.662 | 118.38483 |

Mean forward time fell from 29406.53 to 7923.84 ms. Mean four-step
time fell from 117.627 to 31.696 s (3.71×). Both paths repeated their
own final latent exactly. The final latent PSNR between paths was
62.727 dB. Each arm showed 0 B net growth in Metal currentAllocatedSize.
This counter measures live bytes at synchronous boundaries. W2 still
creates temporary buffers between those boundaries.

## Numerical verification

A separate full-depth forward at sigma 0.6 compared the output with
the CPU FP32 reference built from the same synthetic Q8_0 weights.
For the final comparison the CPU output was retained on a temporary
RAM volume. The checked-in parity test recomputes it in process.

| Metric | Required | Measured |
| --- | ---: | ---: |
| PSNR | ≥48 dB | 65.6598 dB |
| Maximum absolute error | <0.01 | 0.0084760 |
| Cosine | ≥0.9999 | 0.999996668 |
| Net Metal allocation growth on replay | 0 B | 0 B |

The initial FP16 projection outputs missed the maximum error gate
at 0.0111391. Keeping FP32 projection outputs through the following
nonlinearity and representing each embedding input and weight as two
FP16 terms reduced the error. The embedding kernel accumulates the
leading product and the two first-order corrections. Block matrices
use the ordinary FP16 product with FP32 accumulation. Separate kernel
specializations avoid executing the correction logic inside block
projections. Only timings of the passing implementation appear above.

## Convolution selection

These preliminary ABBA runs use the same synthetic 1024² decoder
and latent. A used W2 with the tiled shortcut optimization in both
comparisons. B used a prepared resident plan. Times are seconds.

| B kernel | A1 | B1 | B2 | A2 | RGB dB | Worst patch dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 implicit GEMM | 3.63114 | 4.36792 | 4.28166 | 3.74554 | 68.792 | 66.025 |
| FP16 Winograd F(2×2, 3×3) | 3.52233 | 2.33933 | 2.29227 | 3.54415 | 65.168 | 62.455 |

Only Winograd improved on its baseline. The implicit GEMM candidate
was removed. A first implementation that recomputed the input transform
for each output tile was stopped during profiling and has no ABBA result.

## Decoder verification

A uses the unmodified W2 decoder, including its CPU middle attention
and original shortcut path. Both arms use the same fixed latent.
Each time is a wall-clock measurement in seconds. The second sequence
constructs the plan for every B run, matching the generation path.

| Comparison | A1 | B1 | B2 | A2 | Mean A | Mean B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prepared B | 4.15809 | 2.35055 | 2.30651 | 4.09659 | 4.12734 | 2.32853 |
| Including setup | 4.09500 | 2.70014 | 2.56322 | 4.10476 | 4.09988 | 2.63168 |

Preparing the reusable plan took 0.22994 s in the first sequence.
Both B calls returned exactly the same RGB planes as warm-up and
showed 0 B net Metal allocation growth. Including setup, decoding
improved by 35.8%. Both measurements miss the one-second target.

Against direct CPU FP32 decode, RGB PSNR was 65.168 dB and the
worst of 256 non-overlapping 64×64 RGB patches was 62.455 dB.
PSNR uses the peak absolute value of the full reference and the
mean squared error over the relevant unclipped floats.

A separate integration test used the production positional encoding,
four Euler updates, latent conversion and resident RGB decode. On
that four-step latent, the decoder measured 65.215 dB against CPU
decode of the same latent. This isolates decoder error after sampling.

## Reproduction

Use an optimized test build with eight CPU workers. Run these commands
separately to keep Metal allocation counters and timers isolated.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export CARGO_PROFILE_DEV_OPT_LEVEL=3 CARGO_PROFILE_DEV_STRIP=debuginfo
cargo test --locked -p image-flow --features metal-fixtures --test metal_klein resident_ -- --ignored --nocapture --test-threads=1
cargo test --locked -p image-flow --features metal-fixtures --lib resident_klein_to_rgb -- --ignored --nocapture
cargo test --locked -p image-vae --lib metal_resident_abba -- --ignored --nocapture
```
