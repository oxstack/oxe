# Wave 14 · ARM64 streaming head and dense projections

On `air` the 2048 × 248320 Q6_K sweep improved from 32.043 to
33.604 packed GB/s (+4.87%). This measures one CPU core reading
417,177,600 bytes of synthetic packed weights. The baseline is
[371b6a4](https://github.com/oxstack/oxe/commit/371b6a4a8e1e183e568905847b7f3dfea3d9c629),
including Wave 12. These numbers describe kernel throughput on Apple M2.
Snapdragon throughput, hardware cache allocation and end-to-end token
rates remain unmeasured here.

## Which calls change

Qwen4's repacked `flash_graph.cpp` projection and fused argmax loops call
`g_repack_ops.vl_gemv` through the Rust graph bindings. A single-lane
argmax strip can contain 2048 rows. MiniCPM5's `Engine::mv` and
`mv_lanes` reach the same kernels through the single-lane and multi-lane
entry points in `kernels-sys`. The dispatch decision uses **rows in the
call**, so thread splits, head strips and complete matrices can differ.
Other callers with the same packed shape can also take these paths.
The graph's plane head, sidecars, alternate backends and prefill GEMMs
keep their existing precedence. No extra repack or activation buffer
is needed.

The following defaults apply to assembly-enabled Linux little-endian
AArch64 builds. All other shapes keep their existing dispatch.

* For M=1, use Q4_K, Q5_K and Q6_K at K in {2048, 2560, 3072, 4096}
  and N in {256, 512, 2048, 4096, 6144}. Exclude Q4_K at 4096 × 2048
  because a second streaming run reversed the small gain. Q5_K requires
  the existing unfused minimum correction. Compilers contracting this
  operation retain their fused path.
* Also use Q4_K and Q6_K at M=1, K=2048, N=151936, and Q6_K at
  M=1, K=2048, N=248320.
* Use Q8_0 at M=2, N=2048, K in {2560, 3072, 4096}. The existing
  64-block activation tile covers K=2048. For larger K it revisits
  the panels in a second pass. The new kernel interleaves two raw
  activations in registers and finishes the entire K reduction before
  moving to the next four rows.

## Load schedule and arithmetic

Each LDNP reads two Q registers, eight bytes per row across four
rows. K-quants cover eight rows per panel. The asymmetric kernels
unroll four 64-code steps, adapting the scale gather and decode from
[Wave 13](https://github.com/oxstack/oxe/commit/e827973ce36b032377932652314b84188862ee5b).
Q4_K applies the minimum once per block. Q5_K applies it after each
pair of sub-blocks. The low planes use LDNP. The reusable Q5_K and
Q6_K high planes use LDP. These are architectural hints. The comparison
includes instruction scheduling and arithmetic changes, so it cannot
isolate the effect of LDNP.

Q6_K flips the sign bit of each two-bit high field and carries
`4 × (code − 32)` in a signed byte. The range is −128 through 124.
Even with extreme signed activations and scales, the block sum is
bounded by `256 × 128 × 128 × 128 = 2^29`. Fixed-point `SCVTF #2`
converts that sum divided by four directly to FP32. The original
separate multiply and add remain in block order. Q8_0 uses SMMLA,
then the same per-block FP32 FMA as the reference. All new leaves use
caller-saved registers only. Existing callers have their own frames.

## Reproduction

Run on native ARM64 with GCC, GNU binutils, rustc and the baseline
commit available locally.

```bash
CPU=7 crates/kernels-sys/tests/wave14.sh
CPU=7 crates/kernels-sys/tests/wave14.sh --decode
CPU=7 crates/kernels-sys/tests/wave14.sh --bench
```

The first command compares the assembled candidates directly against
the archived production `oxe_vl_gemv` shim, including candidates held
out of dispatch. It checks the disassembly for calls and stack access.
The Rust harness compares `to_bits()` for every output, inactive lane
and trailing canary. The 640 full cases cross all four formats,
K in {2048, 2560, 3072, 4096}, N in {2048, 4096, 6144, 151936, 248320}
and M=1 through 8. Each matrix combines random data with extreme
panels. Another 3712 cases cover odd block counts, incomplete row
groups, all-zero and extreme codes, signed zero, subnormal, maximum
finite, infinite and NaN scales. The low-level contract writes complete
row groups only. Cargo tests also compare installed dispatch against
ggml on repacked inputs.

## Measurements

Linux aarch64, Apple M2 performance core 7, 16 MiB shared cluster L2,
GCC 16.1.1, `-O3 -fno-fast-math`. Each reported rate is the median of
seven passes with alternating order. Throughput counts packed weight
bytes once per call regardless of lane count. The hot run repeats one
matrix of at most 10 MiB for at least 32 MiB of reads. The streaming run
walks distinct matrices totalling at least 256 MiB per pass, including
full heads. Timing excludes input generation, packing and allocation.
The harness prints format, K, N, M, streaming flag, baseline GB/s,
candidate GB/s and percent change. Background activity and frequency
can move small differences.

### Single-lane sweeps

Median gain across shapes in the decode sweep, before exclusions.
The hot column omits matrices above the working-set limit.

| Format | Hot gain | Hot cases | Streaming gain | Streaming wins |
|---|---:|---:|---:|---:|
| Q4_K | +0.24% | 18 | +0.68% | 21/22 |
| Q5_K | +4.08% | 16 | +4.03% | 20/20 |
| Q6_K | +4.99% | 16 | +4.80% | 22/22 |
| Q8_0 | -2.14% | 13 | -1.56% | 1/20 |

Streaming changes in percent by rows per call. Each cell compares
the two median rates at that shape. K and N are counts of elements.

| Format | K | N=256 | 512 | 2048 | 4096 | 6144 |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K | 2048 | +0.28 | +0.52 | +0.45 | +1.26 | +0.31 |
| Q4_K | 2560 | +0.50 | +0.90 | +0.93 | +0.55 | +0.52 |
| Q4_K | 3072 | +0.57 | +0.57 | +0.79 | +0.32 | +2.35 |
| Q4_K | 4096 | +0.89 | +1.28 | +0.95 | +1.49 | +1.13 |
| Q5_K | 2048 | +4.06 | +2.86 | +4.03 | +4.35 | +3.60 |
| Q5_K | 2560 | +4.07 | +4.02 | +4.06 | +4.03 | +4.18 |
| Q5_K | 3072 | +6.78 | +4.72 | +5.33 | +3.95 | +4.02 |
| Q5_K | 4096 | +3.75 | +3.94 | +4.03 | +3.86 | +3.94 |
| Q6_K | 2048 | +3.82 | +5.27 | +5.05 | +4.67 | +4.03 |
| Q6_K | 2560 | +5.12 | +5.01 | +4.67 | +4.70 | +4.70 |
| Q6_K | 3072 | +5.00 | +4.74 | +5.11 | +4.96 | +4.70 |
| Q6_K | 4096 | +4.70 | +3.71 | +4.70 | +5.03 | +4.89 |
| Q8_0 | 2048 | -1.55 | -1.73 | -1.72 | -1.99 | -1.52 |
| Q8_0 | 2560 | -1.06 | -1.16 | -1.29 | -1.71 | -1.57 |
| Q8_0 | 3072 | -0.83 | +0.12 | -4.55 | -1.11 | -1.06 |
| Q8_0 | 4096 | -1.85 | -1.83 | -2.03 | -1.07 | -2.40 |

| Full sweep at K=2048 | N | Baseline GB/s | Candidate GB/s | Change |
|---|---:|---:|---:|---:|
| Q4_K | 151936 | 33.407 | 33.737 | +0.99% |
| Q4_K | 248320 | 33.610 | 33.484 | -0.37% |
| Q6_K | 151936 | 31.967 | 33.615 | +5.15% |
| Q6_K | 248320 | 32.043 | 33.604 | +4.87% |

The Q4_K 4096 × 2048 result moved from +0.95% to −0.73% and then
+0.42% across runs. The Q8_0 single-lane result at 3072 × 512 was
only +0.12% amid consistent losses. Both stay on the baseline. The
small Q4_K gains are particularly sensitive to machine load. Some
passes overlapped workspace tests on this shared host.

### Verify at N=2048

The K-quant trials looped over lanes inside each packed panel to bound
the reuse distance without staging activations. Repeating unpack and
SDOT cost more than sharing unpack across the existing SMMLA lanes.
Every one of the 84 K-quant streaming comparisons at M=2 through 8
lost. These lane loops compile only in the harness.

| Format | Median hot change | Median streaming change | Streaming wins |
|---|---:|---:|---:|
| Q4_K | −36.54% | −36.25% | 0/28 |
| Q5_K | −47.24% | −47.38% | 0/28 |
| Q6_K | −51.63% | −51.54% | 0/28 |
| Q8_0 | −31.31% | −19.11% | 8/28 |

For Q8_0 the two-lane SMMLA kernel avoids the second weight traversal
once K exceeds 2048. The following rows show M=2 alone. The large
streaming advantage shrinks when both tiles fit in cache.

| K | Hot change | Baseline streaming GB/s | Candidate streaming GB/s | Change |
|---:|---:|---:|---:|---:|
| 2048 | −12.48% | 37.966 | 39.225 | +3.32% |
| 2560 | −1.54% | 27.752 | 44.412 | +60.03% |
| 3072 | +1.04% | 23.715 | 42.260 | +78.20% |
| 4096 | −0.61% | 23.114 | 38.013 | +64.46% |

Keep the existing Q8_0 implementation at K=2048 where the old kernel
already uses one tile. M=3 and 4 had some streaming wins at K=3072
and 4096, but incurred a large hot penalty and read each panel twice.
M=5 through 8 lost all streaming comparisons.

### Integration checks

The new assembly is separate from Wave 13. A trial merge with
[PR #128 at d68d0b7](https://github.com/oxstack/oxe/commit/d68d0b714934f69a9b6b179f82f7d6365c9e4311)
was clean. Both assembly objects and the combined shim compiled and
linked together. No changes to the numerical mode, KV lifetime,
sampling or verification decisions are needed.
