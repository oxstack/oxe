# Klein image experiments on Snapdragon X Elite

These experiments remain off by default. They target packed fast and turbo
generation with the Q8 Klein 4B manifest, Hexagon v73 and 1024 × 1024 output.
Strict generation retains its original path.

## Decoder

Set `OXE_VAE_HMX=fused` with a matching DSP build. The DSP advertises the
new band layouts separately in INFO word 6. The original four layouts remain
available. The host and DSP validate the mapping lengths before dispatch.
A command holds the HVX pool for the batch. When VTCM permits, two aligned
result rows alternate so the next convolution can run during writeback.
The largest layouts retain a single row. The final write drains at each band
boundary.

Same-channel residual pairs use two passes. The first takes ten FP16 NHWC
rows including halos. The second adds eight residual rows. Each band also
carries FP32 weight scales and bias, FP16 GroupNorm affine coefficients and
a halo mask. The two shifted planes hold the unquantized input until HVX
workers apply the affine transform and SiLU, reduce the band range and
interleave unsigned activation bytes. The readout adds the residual in
VTCM. Channel transitions and upsampling retain their existing HVX layouts.

GroupNorm on the second convolution depends on statistics from **all** rows
of the first convolution. A bounded FP16 intermediate remains in shared RAM
(up to 256 MiB). Host workers expand 1024 elements at a time for FP64 sums
in the original row and channel order. The second pass replaces the original
residual rows after the DSP has consumed them. This avoids a full FP32
intermediate, but the entire block cannot stay in the 8 MiB VTCM allocation.

## DiT

Set `OXE_KLEIN_SELECTIVE=1` before starting the process, with
`OXE_KLEIN_FULL_HMX=1` and no CPU split. The existing image default already
uses single-pass K512 FWHT64. The experiment retains that arithmetic for
both projections in all 20 single blocks and both image MLP projections
in double blocks 2 and 3. Other double-block projections use unrotated K256.
The final output head stays on its existing path. A failed placement or
incompatible format returns an error. The two settings can be tested
independently.

## Adreno

The installed Vulkan driver exposed 128-lane subgroups and FP16 arithmetic
without cooperative matrices. A 27-layer tiled Q8_0/FP16 encoder submission
triggered the display GPU watchdog and returned device loss. The prototype
was removed. No timing, cosine agreement or cache reuse is claimed for it.

## Measurement protocol

Use `amdahl_typography_veto` with seed 1729 plus case index, default step
counts (four fast, three turbo), `OXN_ATTENDED=1`, `MemorySwapMax=0`,
`OXE_IMAGE_PROFILE=1`, full HMX placement and `OXE_KLEIN_REQUIRE_HMX=1`.
The warm command repeats the prompt in one process. The gate command pairs
outputs of the same mode, prompt and seed. The pair command separately
decodes a single latent on CPU and the candidate VAE. Mean PSNR is the
arithmetic mean of the six per-image dB values. The patch floor uses the
minimum across all aligned 64 × 64 RGB patches. Text cases require the
expected line on both images. Empty or equally garbled transcripts fail.

## Physical results

Single samples on Snapdragon X Elite, 12 cores, 32 GiB. Baseline
`d8c1d3c4` used `OXE_VAE_HMX=hvx`. Candidate enabled both experiments.
Cold means a new process with a prompt miss. Warm means the second
identical request with prompt, transformer and decoder cache hits. The OS
page cache was uncontrolled. TE placement was unchanged. Differences in
cold starts cannot be attributed to an encoder improvement. Total includes
model construction and PNG encoding. Stage values come from the request
statistics and exclude VAE construction.

| Mode | Build | Cache | TE ms | DiT bind ms | DiT s | VAE s | Total s |
|---|---|---|---:|---:|---:|---:|---:|
| Fast | Base | Cold | 4020.41 | 3145.422 | 25.473 | 4.358 | 37.406 |
| Fast | Both | Cold | 2812.45 | 1352.307 | 25.035 | 3.412 | 32.714 |
| Fast | Base | Warm | 0.62 | 0.387 | 25.503 | 3.298 | 28.839 |
| Fast | Both | Warm | 0.60 | 0.284 | 25.623 | 3.205 | 28.865 |
| Turbo | Base | Cold | 3591.45 | 846.973 | 18.643 | 4.366 | 27.539 |
| Turbo | Both | Cold | 2673.49 | 1181.940 | 19.016 | 3.316 | 26.289 |
| Turbo | Base | Warm | 0.57 | 0.281 | 19.090 | 3.323 | 22.454 |
| Turbo | Both | Warm | 0.60 | 0.274 | 18.786 | 3.141 | 21.963 |

Both combined warm runs retained 80/80 W8A8 linears, zero CPU linears,
3,754,524,672 weight bytes and 24 slots. Baseline used 3,738,009,600 bytes
and 23 slots. In a separate scheduling-only fast trial the resulting PNG
matched the baseline byte for byte. That trial had insufficient surplus
for transformer admission and reloaded weights on request two. It is excluded
from the warm table.

### Warm decoder profile

Milliseconds from the stage profiler. Each decode dispatched 33 convolutions,
including 12 fused pairs on the candidate. Device time includes normalization
and packing for those pairs. Host normalization includes the global statistics.
The combined run missed the one-second decoder target. Even the measured
device interval alone exceeded one second.

| Stage | Fast base | Fast both | Turbo base | Turbo both |
|---|---:|---:|---:|---:|
| Device | 825.4 | 1326.6 | 826.3 | 1326.6 |
| Host pack | 467.1 | 433.2 | 453.8 | 420.0 |
| RPC wait | 17.9 | 21.7 | 18.6 | 20.9 |
| Host unpack | 491.8 | 409.5 | 545.1 | 341.5 |
| Host GroupNorm and SiLU | 944.8 | 537.0 | 892.0 | 513.2 |
| Upsample remainder | 215.3 | 178.5 | 224.2 | 217.1 |
| Mid attention | 261.3 | 221.6 | 288.5 | 224.4 |
| Output norm | 21.2 | 23.5 | 20.6 | 25.1 |
| Output convolution | 36.3 | 35.6 | 35.6 | 33.7 |
| Other | 18.5 | 19.5 | 20.0 | 19.8 |

### Selective DiT veto

The mask trial used the original HVX readout on both sides and enabled
pool and DMA scheduling on the candidate. Values are RGB / worst patch
PSNR in dB. All 12 comparisons were vetoed. None of the candidate text
cases recognized the expected line. Only fast MARKET 247 recognized it
on the baseline. With both experiments enabled, MARKET 247 also failed
at 19.04 / 9.35 fast and 17.87 / 7.74 turbo.

| Case | Fast | Turbo |
|---|---:|---:|
| MARKET 247 | 19.04 / 9.36 | 17.87 / 7.74 |
| 38.95 | 37.37 / 25.69 | 36.75 / 24.69 |
| Portrait | 30.40 / 12.86 | 31.66 / 16.48 |
| Lattice | 25.85 / 15.52 | 27.56 / 17.09 |
| Gradient | 40.47 / 26.02 | 36.53 / 20.16 |
| OPEN 24 | 22.64 / 10.74 | 26.08 / 10.21 |
| Mean / minimum | 29.29 / 9.36 | 29.41 / 7.74 |

### Validation and teardown

The linked Open LLVM skeleton passed the semantic control-flow audit
with zero HVX instructions in 246 T0 symbols. All five audit fixtures
passed. The attended identity-filter probe checks both fused layouts
with nonuniform pixels, channel coefficients and residuals. It exposed a
one-code quantization bias near zero in an earlier build. The measured
candidate rounds magnitude before applying the sign and unsigned offset.

The attended ring SIGTERM test passed. A separate image-server process
completed a 1024² fast request with both experiments, then received
SIGTERM with the cache live. It exited with status 0 after 71.1 ms.
The server's DMA-BUF descriptors accounted for 0 bytes before the request,
4,722,843,648 bytes while resident and 0 bytes at shutdown. No matching
buffer inodes survived in accessible process descriptors. Kernel-wide
DMA-BUF debug accounting was unavailable, so this checks observable
descriptor lifetime only.

### Fused decoder in isolation

Fast generation used the original DiT arithmetic. The fused Klein pair
command now uses direct CPU FP32 with INT8, Winograd, streaming and GPU
disabled. An earlier pass used the packed CPU reference. The candidate
PNGs were identical across the two passes for all six cases. The timing
of a pair includes two decodes and is excluded from the speed table.

| Case | FP32 RGB / patch dB | Packed CPU RGB / patch dB | FP32 and candidate OCR |
|---|---:|---:|---|
| MARKET 247 | 48.81 / 42.41 | 48.60 / 42.14 | Both exact |
| 38.95 | 52.73 / 49.18 | 52.47 / 48.78 | Both empty, veto |
| Portrait | 49.42 / 42.82 | 49.21 / 42.62 | — |
| Lattice | 46.08 / 41.00 | 45.84 / 40.74 | — |
| Gradient | 50.79 / 45.72 | 50.57 / 45.48 | — |
| OPEN 24 | 49.04 / 46.65 | 48.87 / 46.50 | Both incorrect, veto |
| Mean / minimum | 49.48 / 41.00 | 49.26 / 40.74 | Two vetoes |

The six-case mean clears 48 dB. The lattice case falls below 48 dB
individually. The OCR failures and wall time preclude promotion.
