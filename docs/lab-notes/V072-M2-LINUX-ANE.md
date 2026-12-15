# H14 projections on Apple M2 under Linux

On 2026-12-15 the pure Rust H14 program ran through the in-tree
`ane_t6021` driver on an Apple M2 (t8112, 16 GiB, Linux 7.3.0-11-1-ARCH).
The firmware matched its pin, the device tree and driver were bound,
and both the H14 DRM and Vulkan probes passed. No ABI change was needed.
The hardware example opens the device explicitly and propagates failures.

**The integer smoke passed. Random FP16 was not bit-exact.** The standalone
8×256×256 test averaged 1.134 ms over 100 warm calls (0.924 GFLOP/s).
The [measurement file](V072-M2-LINUX-ANE.json) records a second sweep.
All 2,048 integer results matched Emu. For random inputs of the same shape,
1,935 matched, with maximum absolute error 0.00390625 and relative RMSE
0.00005868. The CPU loop was faster than the ANE on every shape.
These results do not qualify the ANE for strict inference or change routing.

## Dispatch and overlap

- The second integer run averaged 1,132.90 µs per eight rows, with a
  1,147.04 µs p95 and 0.926 GFLOP/s (0.000926 TFLOP/s). Both eight-row
  256-wide cases repeated 100 times with the same outputs.
- Across 100 single-row calls, the interval from packed input to readable
  output averaged 137.73 µs (118.48 µs median). It includes output clearing,
  synchronous EXEC and device work. Pure ioctl overhead remains unisolated.
  A 16-repeat request returned Unsupported at the in-tree ABI guard.
  Every distinct row therefore uses its own dispatch.
- On 256×256×256 random inputs, one resident ANE projection and eight
  Vulkan projections took 67.51 ms serially and 48.52 ms concurrently
  (ten trials per mode, 1.39× speedup, both outputs checked). Separate
  threads used independent buffers. This measures overlapping end-to-end
  calls, including GPU setup. There was no device trace to establish
  simultaneous arithmetic or quantify kernel overlap.

## Shape sweep

M rows by D inputs by D outputs. The first row uses integers and all
subsequent rows use seeded random fractions. Times are arithmetic means.
Vulkan always computes 256 rows, including zero padding for smaller M.
The first three error columns compare ANE to tiled Emu. The last compares
ANE to one full FP32 accumulation rounded once to FP16.

| M | D | ANE ms | ANE GFLOP/s | CPU ms | Vulkan ms | Max abs | Rel RMSE | Exact bits | Full rel RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 256 | 1.133 | 0.926 | 0.040 | 3.923 | 0 | 0 | 100.00% | 0 |
| 8 | 256 | 1.137 | 0.923 | 0.041 | 3.869 | 0.00390625 | 5.87e-05 | 94.48% | 5.87e-05 |
| 32 | 256 | 4.527 | 0.926 | 0.169 | 4.333 | 0.0078125 | 7.11e-05 | 94.10% | 7.11e-05 |
| 64 | 256 | 9.129 | 0.919 | 0.332 | 3.803 | 0.015625 | 7.86e-05 | 93.69% | 7.86e-05 |
| 256 | 256 | 36.379 | 0.922 | 1.282 | 3.792 | 0.0078125 | 7.96e-05 | 93.82% | 7.96e-05 |
| 8 | 512 | 92.086 | 0.046 | 0.392 | 7.655 | 0.0078125 | 9.66e-05 | 96.00% | 0.000366 |
| 32 | 512 | 108.311 | 0.155 | 1.658 | 7.525 | 0.015625 | 9.59e-05 | 96.41% | 0.000362 |
| 64 | 512 | 136.620 | 0.246 | 3.096 | 7.195 | 0.015625 | 0.000103 | 96.00% | 0.000363 |
| 256 | 512 | 229.619 | 0.585 | 5.234 | 4.558 | 0.03125 | 0.0001 | 96.12% | 0.000361 |
| 8 | 1024 | 472.529 | 0.036 | 1.654 | 9.607 | 0.015625 | 0.00011 | 93.96% | 0.000332 |
| 32 | 1024 | 597.177 | 0.112 | 2.504 | 6.017 | 0.03125 | 0.000116 | 94.11% | 0.000336 |
| 64 | 1024 | 649.403 | 0.207 | 5.065 | 5.991 | 0.03125 | 0.000113 | 94.06% | 0.000335 |
| 256 | 1024 | 1173.924 | 0.457 | 20.238 | 6.080 | 0.03125 | 0.000114 | 94.19% | 0.000333 |
| 7 | 2048 | 2104.378 | 0.028 | 5.724 | 9.564 | 0.03125 | 0.000128 | 90.89% | 0.000326 |

The last case uses the block length and hidden width of MiniCPM5 DSpark
with synthetic square weights. It measures one projection only.

## Method

- Rust 1.99.1 release build with repository defaults. One warm-up per
  shape, then five trials except for the soaks and overlap runs above.
  Effective rates use 2MD² useful operations divided by mean time.
  Concurrent and serial rates count all nine projections. Timings include
  normal system activity without core pinning or clock control.
- The LCG restarts at 739 per case and fills inputs then weights.
  Integer values range from −1 to 2. Random values use the top 24 bits
  scaled to [−1, 1) before FP16 conversion. Relative RMSE is the L2 error
  divided by the reference L2 norm. Exact matches compare binary16 bits.
- Rust packs weights before timing. A 256-wide program stays resident.
  Larger projections stream (D/256)² programs through a single resident
  slot, including program replacement, buffer allocation, row copies and
  host reduction in the timing. Each tile processes M rows before eviction.
  Emu sums products in FP32 per tile. Both tiled paths return FP16 partials,
  add them on the CPU in FP32, then round to FP16. This intermediate
  rounding matters when comparing with the full reference.
- CPU uses a single-thread Rust loop over pre-widened FP32 operands.
  Asahi Vulkan uses the synchronous image projection helper, including
  pipeline setup, FP16 packing, submission and FP32 readback. Weights
  are transposed before timing. All GPU checks matched the full reference
  after rounding to FP16. Timings characterize these APIs and workloads,
  without estimating peak hardware throughput.

## Reproduce on a configured M2

```sh
omarchy-ane-check
cargo run --release -p oxe-cli --bin oxe -- doctor
cargo run --release -p oxe-ane --example projection -- h14
cargo run --release -p oxe-ane --features bench-vulkan --example h14_bench
```

The final command emits the JSON rows. The accompanying file adds the
platform, firmware check and standalone smoke result.
