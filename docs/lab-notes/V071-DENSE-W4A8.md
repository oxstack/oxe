# Dense W4A8 on the Yoga Slim 7x

Preview on Linux aarch64, Hexagon v73, based on `49c5b80`. Set the Ideogram
manifest field `"hmx": "w4a8"` to opt in on fast or turbo. Strict is unchanged.
The loader selects W8A8 on a W8-capable skeleton missing bit 19. The previous
rounded-then-expanded W4 cache, legacy fallback, group 64, group 128 and W8
records have separate identities. No installed DSP binary needs replacing.

## Wire format and execution

The integer GEMM command (18) adds flag 0x20. Each 32-column record contains
16 × group bytes of weights, 32 FP32 scales and 32 signed 32-bit bias values.
The packer rounds each channel group to nearest even in [-7, 7], using
max(abs(w)) / 7. Each byte holds corresponding lanes from two adjacent
128-byte HMX weight vectors, first in the low nibble, biased by 8. The
bias correction is -128 × sum(q) for the unsigned activation offset.

A strided DMA places each record at the end of its expanded VTCM space.
HVX reads forward and expands into the preceding space. This preserves the
existing HMX weight.b layout and keeps metadata in place. With three strips
and dedicated HVX workers, the combine for strip s expands s+2 while the
driver issues HMX for s+1. The two-strip and weight-stationary cases expand
synchronously. The expanded VTCM budget stays unchanged.

Group 128 transfers 2,304 instead of 4,352 bytes per record, a 47.1%
reduction including metadata. Group 64 uses 1,280 bytes per 64 inputs.
The HMX two-pass readout shifts by 2 or 1 respectively, enough for the
worst-case signed product sum. The W8 baseline uses three passes. The
latency comparison includes this readout change and the packed transfer.
The attention path gathers one head of K and V per key tile on relaxed
256-wide heads, at most 128 KiB per active worker. Key order is unchanged.

## Reproduction

Use the system open-source FastRPC ABI headers. The build audits the
driver disassembly. The measured skeleton SHA-256 was
`ca52a615481868599cc3ae88404fa791f043ebaae8b9d3a3d9118954e7724fd7`,
with zero HVX instructions in 100 checked T0 symbols.

```bash
out=$(mktemp -d)
bash npu/oxn/dsp/build-open-llvm.sh --out "$out"
FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so \
  DSP_LIBRARY_PATH="$out;/usr/share/qcom/hexagon/v73" OXN_ATTENDED=1 \
  cargo test --release -p oxn --features device --lib -- \
  --ignored --nocapture --test-threads 1 dense_w4_matches_expanded_records_live ideogram_dense_groups
```

## GEMM timings and accuracy

Each cell gives backend time in ms and relative RMSE against 1,024 sampled
FP32 dot products on deterministic synthetic data. M=512 and M=1024 use the
median of three calls. M=1 and M=1044 are single tail checks. Timings exclude
host packing and activation staging. Small M and group 64 can be slower.

| K | O | M | W8 g128 | W4 g128 | W4 g64 |
|---:|---:|---:|---:|---:|---:|
| 4608 | 13824 | 512 | 24.89 / 0.56% | 16.23 / 7.17% | 30.30 / 7.07% |
| 4608 | 13824 | 1024 | 51.43 / 0.55% | 31.95 / 6.80% | 60.29 / 6.94% |
| 4608 | 13824 | 1 | 8.86 / 0.53% | 9.53 / 6.68% | 18.48 / 6.56% |
| 4608 | 13824 | 1044 | 52.89 / 0.54% | 34.00 / 7.11% | 64.45 / 7.07% |
| 4608 | 12288 | 512 | 22.23 / 0.58% | 14.52 / 7.20% | 27.28 / 7.15% |
| 4608 | 12288 | 1024 | 45.96 / 0.55% | 28.39 / 7.08% | 54.43 / 7.12% |
| 4608 | 12288 | 1 | 7.89 / 0.49% | 8.49 / 6.53% | 16.59 / 6.38% |
| 4608 | 12288 | 1044 | 47.19 / 0.54% | 30.35 / 7.24% | 57.52 / 6.99% |
| 12288 | 4608 | 512 | 24.84 / 0.49% | 16.65 / 6.55% | 31.44 / 6.30% |
| 12288 | 4608 | 1024 | 49.56 / 0.48% | 33.16 / 6.28% | 62.63 / 6.25% |
| 12288 | 4608 | 1 | 7.96 / 0.52% | 8.67 / 6.68% | 16.43 / 6.50% |
| 12288 | 4608 | 1044 | 52.64 / 0.52% | 37.84 / 6.83% | 84.15 / 6.83% |
| 4608 | 4608 | 512 | 8.93 / 0.56% | 6.02 / 7.21% | 11.33 / 7.27% |
| 4608 | 4608 | 1024 | 18.33 / 0.58% | 11.85 / 7.16% | 22.16 / 7.33% |
| 4608 | 4608 | 1 | 3.04 / 0.49% | 3.26 / 6.29% | 6.16 / 6.29% |
| 4608 | 4608 | 1044 | 18.88 / 0.54% | 12.64 / 6.77% | 23.74 / 6.61% |

At M=96, K=512, O=544 the packed and explicitly expanded versions of
the same W4 weights matched bit for bit across all output halves for both
groups, independently on Emu and on v73. The one-real-row tests compare
all device columns with Emu for each large shape. W4 device-to-Emu
relative RMSE was 0.302–0.334%, versus 0.295–0.317% for W8. The scalar
reference and DSP differ in activation quantization and floating point
rounding. The packed-record check does not establish cross-backend identity.

## End-to-end image measurements

The prompt was “A letterpress card reading OXE”, 512×512, seed 7, one
image, via the image-flow job runner in a fresh process. The W8 reference
is the prior PR #183 warm run. Each W4 run used the isolated skeleton,
a warm packed cache, 23 GiB scope memory limit and MemorySwapMax=0.
Stage times come from host wall clocks around the projection and attention
calls. DiT includes placement, activation staging, HMX, attention and other
block work. HMX here includes command submission and synchronization.
The historical strict total has no comparable stage trace.

| Metric | Historical strict | W8 fast | W8 turbo | W4 fast | W4 turbo |
|---|---:|---:|---:|---:|---:|
| Steps / skips | — | 8 / 0 | 6 / 1 | 8 / 0 | 6 / 0 |
| Text encoder s | — | 5.20 | 5.24 | 2.71 | 2.78 |
| DiT total s | — | 102.55 | 61.44 | 74.20 | 50.14 |
| Placement s | — | 3.78 | 2.56 | 1.75 | 1.33 |
| Input staging s | — | 1.50 | 0.90 | 1.60 | 1.07 |
| DiT HMX s | — | 57.99 | 34.37 | 38.06 | 25.32 |
| Attention s | — | 26.60 | 15.05 | 21.92 | 13.92 |
| VAE s | — | 1.18 | 1.13 | 1.15 | 1.06 |
| Total s | 2,144 | 108.93 | 67.81 | 78.07 | 53.97 |
| Peak RSS GiB | — | 1.73 | 1.77 | 2.00 | 2.10 |
| Speedup vs strict | 1× | 19.68× | 31.62× | 27.46× | 39.72× |
| Process swap bytes | — | 0 | 0 | 0 | 0 |

The W4 transformer cache has 170 files (4.538 GiB, group 128). The text
encoder adds 252 files (4.043 GiB, group 64). Together these use 8.581 GiB
versus 15.45 GiB for W8, a 44.5% reduction. This counts only the active
variant, including checksums. Neither warm run repacked any weights.
Allocated CMA capacity, peak RSS and cache size are distinct. Peak RSS rose
in these runs. An earlier warm pass with concurrent builds took 88.35 s
fast and 57.12 s turbo. The table uses a subsequent pass after builds.

Both images read OXE with outlined letters. W4 changed the composition
and ink texture. With group 128 in the encoder as well, turbo produced
duplicated lettering. Group 64 there restored legibility. Keep W4 opt-in.
Relative to the PR #183 images, fast scored 12.99 dB PSNR and 0.692 SSIM,
turbo 12.50 dB and 0.728. SSIM uses non-overlapping 8×8 RGB windows,
population moments, K1=0.01 and K2=0.03. These are single-prompt results.
The W4 turbo trajectory rejected both forecasts, so it ran 1,020 DiT
projections versus 855 for W8 turbo.

| Output | SHA-256 |
|---|---|
| Fast PNG | `3ea642f425895843f6f3428fa8a1a8a33d2c9c5bbfc18f44db7f6c7f4c6bebba` |
| Turbo PNG | `2d5e10358ad8ef1de50570f90cfc68923266355f970627f97622a43be59b3586` |
