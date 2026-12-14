# v0.7.0 image preview on Snapdragon X Plus

14 December 2026 · Linux AArch64 · Snapdragon X Plus, eight Oryon cores, 32 GiB RAM, 2 GiB CMA, Hexagon v73. The measurements cover synthetic Ideogram 4.6 blocks. No checkpoint, reference image or generated image was used.

## Measured wall time for one block

D = 4608, FFN = 12288, 18 heads of width 256. Each shape includes 128 conditioning positions in addition to the latent grid. One timed call per cell, in seconds. Ratios use the previous eight-thread f32 CPU implementation at the same shape.

| Path | 512², L = 1152 | Speedup | 1024², L = 4224 | Speedup |
|---|---:|---:|---:|---:|
| CPU before, 39d7a99 | 6.2332 | 1.00× | 35.8979 | 1.00× |
| CPU strict, online | 5.7679 | 1.08× | 21.3498 | 1.68× |
| ARM SMMLA, approximate | 0.7899 | 7.89× | 4.6997 | 7.64× |
| HMX FP16 | 0.8251 | 7.55× | 4.6417 | 7.73× |
| HMX W8A8 | 1.0634 | 5.86× | 5.0574 | 7.10× |
| HMX W4 rounded, expanded to W8 | 1.0747 | 5.80× | 5.0863 | 7.06× |

CPU before and after ran consecutively. Linux reported a peak RSS of 803,220 KiB for the baseline executable and 878,376 KiB for the new executable running all four CPU modes. The earlier baseline binary used the same harness with the original per-query attention and linear loops extracted into a callable layer. Timing includes synthetic matrix generation, input and rotary setup, modulation, both residual branches, five block projections, normalization, attention and any device opening, packing and teardown. Output finiteness was checked after timing. Device runs use full rows and CPU attention. FP16, W8 and W4 all change arithmetic. No equivalence or perceptual quality conclusion follows from a finite output.

For a late block with only the minimum active fraction, the CPU benchmark measured 0.5730 s at 896 rows and 2.9688 s at 3200 rows for fast, and 0.5062 s at 640 and 1.8037 s at 2176 for turbo. These runs select the compact shape directly. The miniature graph test separately traces an evaluated step from seven rows in the probe to five in every remaining projection, preserving both text rows and the reference. Changing regions may increase the real active fraction. The sparse bound is conservative. There is no measured 60–80% tile saving.

Results are sensitive to system load and device startup. In an earlier run CPU before took 5.7780 and 34.7124 s, strict online took 5.7424 and 21.1662 s, and SMMLA took 0.8230 and 6.2093 s. An earlier open-LLVM FP16 run took 1.5198 and 4.4928 s. An initial run on the installed older DSP library gave 1.3194 and 18.3255 s for the old FP16 path and refused W8 placement. The DSP binary changed as well as host code, so that comparison cannot isolate a kernel speedup.

## Projected denoising time per image, in minutes

These scenarios cover the transformer blocks only. Add checkpoint I/O, text encoding, input and final projections, VAE and PNG handling for actual wall time. Neither 2048² nor 4096² was timed. Long-grid estimates are especially uncertain because the attention accumulator changes above 8192 rows and memory traffic can dominate.

| Path | 512² | 1024² | 2048² | 4096² |
|---|---:|---:|---:|---:|
| CPU strict | 39.2 | 145.2 | 739.4 | 5674.1 |
| SMMLA full rows | 5.4 | 32.0 | 296.8 | 3914.0 |
| HMX FP16 | 5.6 | 31.6 | 295.2 | 3907.9 |
| HMX W8A8 | 7.2 | 34.4 | 306.3 | 3951.8 |
| Expanded W4 | 7.3 | 34.6 | 307.1 | 3954.9 |
| Fast scenario | 3.9 | 22.0 | 201.6 | 2609.4 |
| Turbo scenario | 3.0 | 15.2 | 134.5 | 1720.4 |

Each image has 12 full-row probes and 33 deeper blocks per evaluated step. Full-row scenarios evaluate all 12 steps. Fast assumes one accepted SpeCa skip in each half and 75% late output retention. Turbo assumes two skips in each half and 50% retention. Both scenarios include the measured SMMLA sparse-check path, with no extra tile-skip discount. These are illustrative assumptions. The block timings at 512² and 1024² are used directly. For larger grids, use `L = 128 + active patches` and `seconds = L × (full_1024_seconds / 4224 + b × (L − 4224))`. The common CPU attention curvature `b = 1.24562e-07` is the slope of seconds per row against L from the two FP16 hybrid observations. This two-point model conflates overhead and attention. It is unsuitable for a release performance claim.

## Reproduction and safety

```sh
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
cargo build --release --locked -p image-npu --features device --bin ideogram-block
target/release/ideogram-block cpu asm fast turbo
out=$(mktemp -d)
npu/oxn/dsp/build-open-llvm.sh --out "$out"
export ADSP_LIBRARY_PATH="$out;/usr/share/qcom/hexagon/v73"
export DSP_LIBRARY_PATH="$ADSP_LIBRARY_PATH"
# Run only during an attended exclusive device window with oxe initially active.
(
  set -e
  trap 'systemctl --user start oxe' EXIT
  systemctl --user stop oxe
  grep Cma /proc/meminfo
  for mode in w4 w8 fp16; do
    OXN_ATTENDED=1 OXN_DOORBELL=on target/release/ideogram-block "$mode"
    grep Cma /proc/meminfo
  done
)
curl --retry 10 --retry-connrefused -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8090/v1/models
```

The open-LLVM skeleton SHA-256 was `bce6b743e57d75f063c1c13c03ca596d7fa022cd63d15d1393ea6125022b4edc`. The build checked 100 T0 symbols with zero HVX instructions. Doorbell was requested. There was no independent transport trace. The host writes activation panels into mapped buffers and reads results into f32 rows. Packing and readback still cost time. Each panel contains at most 512 rows.

The service was stopped gracefully during device measurements. Free CMA was 1,961,344 KiB before and after each final format, recovering 100% of the starting free allocation. Total CMA was 2,097,152 KiB. After restart the models endpoint returned HTTP 200.

The geometry tests cover the 6:1 boundary, full 4K output and the 20,480 reference-token limit. The online test compares a 137-row multi-head fixture to dense attention within 1e-6, checks a 65,536-key walk with one query and exercises a deliberately skippable tile. The 12-step miniature projection test checks cached versus recomputed equality at zero ULP. Online normalization can change rounding versus the old dense loop. Halo tests check exact f32 equality including upsampling and the channel-changing residual branch. Full-image peak RSS, delivered pixel quality and real checkpoint throughput remain open.
