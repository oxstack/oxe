# Wave 13 · Streaming packed K-quants on air

The four-row leaves beat the [v0.6.0 release](https://github.com/oxstack/oxe/tree/62292f7d4d97427df67f904b61823aa794938113)
in all 36 streaming cases. The two-row loads lost all 36 and stay in the
test binary. This work starts at [41600f4](https://github.com/oxstack/oxe/commit/41600f43bc3830a66ede26bef20815a668082209)
and uses the [Wave 12](https://github.com/oxstack/oxe/blob/21724c6d7343ae0b33c233ee29055d06b63ab029/crates/kernels-sys/csrc/oxe_wave12_decode.S)
Q4_K and Q6_K panel arithmetic.

| Format | Median hot gain | Median streaming gain | Streaming range | Median vs control, streaming |
|---|---:|---:|---:|---:|
| Q4_K | +3.52% | +4.42% | +3.83 to +5.50% | +0.51% |
| Q5_K | +3.97% | +3.89% | +3.17 to +4.32% | −0.09% |
| Q6_K | +3.98% | +4.87% | +4.21 to +5.38% | +0.36% |

Each percentage compares median packed GB/s for the four-row leaf with
the release or control for the same shape. Summary medians weight each
of the 12 shapes equally, including the two Q6_K holdouts.

## What ships

* Q4_K and Q6_K use the new path for single-lane slices of multi-expert
  tensors with K in {2048, 2560, 3072, 4096} and N in {64, 256, 2048}.
  Q6_K keeps the existing dispatch at 2560 × 256 and 4096 × 2048 because
  the Wave 12 control was marginally faster. The engine checks the existing
  sidecar first. The tensor's expert count is a proxy for reuse. It cannot
  identify the current contents of a CPU cache. Dense and shared Q4_K
  and Q6_K projections retain their usual dispatch.
* Q5_K uses all 12 measured shapes for single-lane decode when the
  compiler rounds the minimum term separately. The existing fused path
  stays in place when the compiler contracts the multiply and subtract.
* Other shapes, multi-lane kernels and assembly-disabled builds retain
  their existing paths. N counts rows passed to a single kernel call,
  which can be a slice of a larger projection. Q4_K_S model files use
  the Q4_K path only for tensors actually packed as Q4_K.

## Load schedule and interpretation

Each x8 stripe has eight contiguous bytes per row. The D-register
version loads two rows per LDNP and pays an INS to prepare each SDOT
operand. The Q-register version loads four rows directly. Both use a
single activation broadcast across all eight rows. The functions use
caller-saved registers and no stack. The harness checks the disassembly
for calls and stack references.

Only the single-use low planes receive LDNP. The high planes of Q5_K and
Q6_K are reused four and two times respectively. They use ordinary LDP,
as do the activation sums. Q4_K and Q5_K low planes start at offsets
128 and 384 with strides 1152 and 1408 bytes. They preserve 128-byte
alignment from an aligned base. Q6_K starts at 144 with stride 1680.
Its alignment rotates by 16 bytes per record. The leaf preserves the
packed layout without padding, extra reads or a repack pass.

The Q4_K and Q6_K controls use Wave 12 arithmetic with LDP and its original
prefetches. In Q4_K the independent activation pointer increment moves
to the end of the block. Wave 13 removes the prefetches and unrolls both
halves of Q6_K so the paired loads encode the group displacements. The first
looped Q6_K trial usually lagged Wave 12. The final small differences
against Wave 12 may be sensitive to clock speed and run noise.

Q5_K originally reloaded the minimum scale each step and lost to the
release. Unrolling four steps allows immediate shifts for the high bits
and keeps both scaled minima in registers. The Q5_K control uses that
same schedule with LDP. Its near tie with LDNP suggests that the
schedule accounts for most of the Q5_K improvement.

LDNP supplies a locality hint. These timings cannot establish cache
bypass, activation residency or memory-controller traffic. They measure
one Apple M2 performance core on Linux AArch64 (air, CPU 7, shared 16 MiB
L2, GCC 16.1.1). Snapdragon X and end-to-end model throughput remain
unmeasured here.

## Reproduction and parity

Run on Linux AArch64 with the v0.6.0 commit available locally.

```sh
CPU=7 crates/kernels-sys/tests/wave13.sh --bench
cargo test --locked -p kernels-sys wave13_expert_dispatch_matches_ggml
OXE_ASM_KERNELS=off cargo test --locked -p kernels-sys wave13_expert_dispatch_matches_ggml
```

All 6,108 format, shape and pattern cases passed for both LDNP widths
and their controls. The Cargo check against ggml passed with assembly
enabled and disabled. Disassembly of the three production leaves matched
the corresponding trial instructions after normalizing code addresses.

The shell runner builds the frozen release shim and assembly and links
them with the control and both LDNP widths. Every comparison uses
`f32::to_bits()`. The standalone checks cover K from zero through 16640,
partial blocks, all four requested widths, small odd N, and large
projections up to N = 128256. Only complete 256-element blocks and
eight-row panels participate under this internal ABI. Canaries verify
that trailing rows remain untouched. Inputs include random codes,
−128, 127, zero, all ones, signed zero, half subnormals, maximum finite
scales, infinities and NaNs. The Cargo test separately repacks rows and
checks production dispatch against ggml, including fallback sizes.

## Measurements

Each cell lists **release / control / LDNP two rows / LDNP four rows**
in decimal GB/s of packed weights including headers. Hot passes repeat
one matrix for at least 32 MiB. Streaming passes traverse distinct,
prepopulated matrices totaling at least 256 MiB per pass. Both reuse a
single Q8_K activation. The runner rotates the order, discards one
warm-up round and reports nine-sample medians. These synthetic streams
approximate cold expert reads within a larger decode workload.

| Format | K × N | L2 hot | DRAM streaming |
|---|---:|---:|---:|
| Q4_K | 2048 × 64 | 32.820 / 33.947 / 29.755 / 34.009 | 32.245 / 33.346 / 29.423 / 33.479 |
| Q4_K | 2048 × 256 | 32.814 / 33.987 / 29.724 / 33.999 | 31.959 / 33.513 / 29.494 / 33.703 |
| Q4_K | 2048 × 2048 | 32.845 / 34.019 / 29.777 / 34.070 | 31.915 / 33.466 / 29.493 / 33.670 |
| Q4_K | 2560 × 64 | 32.858 / 33.968 / 29.762 / 34.030 | 32.154 / 33.475 / 29.425 / 33.564 |
| Q4_K | 2560 × 256 | 32.855 / 33.799 / 29.728 / 34.004 | 32.149 / 33.459 / 29.457 / 33.578 |
| Q4_K | 2560 × 2048 | 32.871 / 34.021 / 29.780 / 34.069 | 32.127 / 33.520 / 29.506 / 33.679 |
| Q4_K | 3072 × 64 | 32.883 / 33.984 / 29.544 / 33.912 | 32.084 / 33.451 / 29.341 / 33.634 |
| Q4_K | 3072 × 256 | 32.732 / 33.331 / 29.349 / 33.836 | 32.229 / 33.532 / 29.364 / 33.646 |
| Q4_K | 3072 × 2048 | 32.885 / 34.030 / 29.656 / 34.046 | 32.168 / 33.543 / 29.524 / 33.689 |
| Q4_K | 4096 × 64 | 32.912 / 33.668 / 29.642 / 33.870 | 32.232 / 33.230 / 29.460 / 33.573 |
| Q4_K | 4096 × 256 | 32.900 / 33.729 / 29.748 / 34.040 | 32.330 / 33.225 / 29.532 / 33.689 |
| Q4_K | 4096 × 2048 | 32.886 / 33.724 / 29.775 / 34.041 | 32.271 / 33.186 / 29.485 / 33.553 |
| Q5_K | 2048 × 64 | 25.571 / 26.675 / 24.516 / 26.653 | 25.318 / 26.254 / 24.207 / 26.320 |
| Q5_K | 2048 × 256 | 25.622 / 26.647 / 24.497 / 26.624 | 25.288 / 26.256 / 24.079 / 26.269 |
| Q5_K | 2048 × 2048 | 25.633 / 26.644 / 24.494 / 26.664 | 25.332 / 26.365 / 24.251 / 26.334 |
| Q5_K | 2560 × 64 | 25.583 / 26.670 / 24.513 / 26.649 | 25.254 / 26.361 / 24.248 / 26.344 |
| Q5_K | 2560 × 256 | 25.448 / 26.425 / 24.433 / 26.563 | 25.354 / 26.347 / 24.263 / 26.308 |
| Q5_K | 2560 × 2048 | 25.618 / 26.645 / 24.495 / 26.666 | 25.359 / 26.344 / 24.223 / 26.328 |
| Q5_K | 3072 × 64 | 25.610 / 26.634 / 24.458 / 26.599 | 25.312 / 26.366 / 24.274 / 26.333 |
| Q5_K | 3072 × 256 | 25.638 / 26.636 / 24.463 / 26.636 | 25.379 / 26.330 / 24.246 / 26.347 |
| Q5_K | 3072 × 2048 | 25.645 / 26.663 / 24.492 / 26.663 | 25.357 / 26.331 / 24.246 / 26.344 |
| Q5_K | 4096 × 64 | 25.595 / 26.631 / 24.480 / 26.609 | 25.339 / 26.323 / 24.259 / 26.274 |
| Q5_K | 4096 × 256 | 25.620 / 26.659 / 24.506 / 26.570 | 24.542 / 25.497 / 23.521 / 25.319 |
| Q5_K | 4096 × 2048 | 25.644 / 26.640 / 24.492 / 26.642 | 25.245 / 26.325 / 24.237 / 26.233 |
| Q6_K | 2048 × 64 | 30.238 / 32.131 / 29.735 / 32.611 | 30.625 / 31.997 / 29.415 / 32.133 |
| Q6_K | 2048 × 256 | 31.216 / 32.474 / 29.768 / 32.525 | 30.584 / 31.994 / 29.437 / 32.140 |
| Q6_K | 2048 × 2048 | 31.231 / 32.515 / 29.795 / 32.541 | 30.589 / 31.963 / 29.391 / 32.119 |
| Q6_K | 2560 × 64 | 31.367 / 32.503 / 29.797 / 32.526 | 30.697 / 32.005 / 29.336 / 32.070 |
| Q6_K | 2560 × 256 | 31.293 / 32.470 / 29.775 / 32.519 | 30.677 / 32.038 / 29.404 / 31.967 |
| Q6_K | 2560 × 2048 | 31.306 / 32.502 / 29.809 / 32.580 | 30.669 / 32.042 / 29.420 / 32.095 |
| Q6_K | 3072 × 64 | 31.267 / 32.458 / 29.743 / 32.507 | 30.607 / 31.945 / 29.435 / 32.134 |
| Q6_K | 3072 × 256 | 30.588 / 31.932 / 29.451 / 31.381 | 28.303 / 29.668 / 27.367 / 29.826 |
| Q6_K | 3072 × 2048 | 29.349 / 31.487 / 27.872 / 30.708 | 30.669 / 32.008 / 29.421 / 32.120 |
| Q6_K | 4096 × 64 | 31.275 / 32.456 / 29.756 / 32.491 | 30.632 / 32.011 / 29.414 / 32.097 |
| Q6_K | 4096 × 256 | 31.300 / 32.224 / 29.665 / 32.234 | 30.662 / 32.028 / 29.422 / 32.149 |
| Q6_K | 4096 × 2048 | 31.332 / 32.532 / 29.812 / 32.582 | 29.542 / 31.050 / 28.482 / 30.984 |
