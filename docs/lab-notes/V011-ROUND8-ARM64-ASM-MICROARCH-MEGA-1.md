# Round 8 ARM64 kernel checks

[Kernel revision](https://github.com/oxstack/oxe/commit/381f39186ce68e605ceac2cb1a7270ff3d19b36c) · [Extended harness](https://github.com/oxstack/oxe/commit/398d05e3785e3c00b915e9ab965c4977eddb2b06) · [Round 7 baseline](https://github.com/oxstack/oxe/commit/25698a265c802f2ac070c385e74c2a56c99cefc2)

## Evidence and scope

These are instruction counts and correctness checks under emulation. Snapdragon throughput, cache misses and wall time still require measurement on hardware. Wider kernels sometimes trade stack traffic for a second traversal. The largest risks are LUT4 at 9–16 lanes, MiniCPM5 scale decoding and the eight-row OXQ3P path.

Run `tools/lab/round8/run.sh` from the repository root with a GNU AArch64 cross toolchain, Clang, an ARM64 Linux sysroot, QEMU and Darwin LLD. The script accepts `GCC_ROOT`, `SYSROOT`, `QEMU` and `LD64`. The run used GCC 16.2.0, Clang 23.1.5 and QEMU 11.1.3 with CPU max.

All 34 units assembled with each Linux assembler and with Clang targeting arm64 macOS 15. Wave 2 includes Wave 7. STQ uses the concatenation from the Rust build. The GNU and LLVM ELF text sections matched byte for byte before relocation. Both ELF sets passed a relocatable link. The Darwin dylib link allowed two production imports, `_oxe_w10_lanes` and `_oxe_ggml_cpp_v86_oxe_w8_down2`. Assembler and linker warnings were fatal. Darwin coverage ends at linking.

### Direct scalar comparisons

After rebasing onto `44a1088e`, the harness also checks the three-wide Q8 kernel added on main. GCC and Clang passed all 65,282 BF16 encodings at all eight widths. The table below records the original seven-width run.

The harness links the kernels below into two Linux executables with the GNU linker. It compiles the reference separately with each compiler and disables implicit multiply-add contraction. The graph reference explicitly uses fused multiply-add where the solve requires it. All checked output bits agreed.

| Workload | GCC | Clang |
| --- | ---: | ---: |
| WY solve, rows 1–64, separate buffers and in place | 128 | 128 |
| Reflection, rows 1–256, state and projection | 256 | 256 |
| Quant32 blocks including zeros and subnormals | 65,536 | 65,536 |
| BF16 peak encodings including both infinities, widths 1, 2, 4–8 | 65,282 × 7 | 65,282 × 7 |
| Q5 single-token prefixes, 1–32 consecutive blocks | 32 | 32 |
| Integer 8×8 dot | 1 | 1 |
| Scaled 8×8, five subgroup settings, three rounding orders, overwrite and accumulate | 30 | 30 |
| QSA scans, FP16 and FP32 queries, 4–2,048 keys by powers of two and an output canary | 20 | 20 |

### Crate tests under QEMU

Rust 1.100.1 built the locked library tests for `aarch64-unknown-linux-gnu`. The target C and assembly toolchains were GCC with libgomp and Clang with libomp. Both used the same pinned ggml libraries built for ARMv8.6-A. Rust `global_asm!` uses LLVM in both crate runs. The separate assembler comparison above includes these sources. Counts below cover the selected crate tests, including differential checks and unit tests. They do not imply an independent scalar oracle for every symbol.

| Crate | GCC passed | Clang passed | Ignored per build |
| --- | ---: | ---: | ---: |
| kernels-sys | 25 | 25 | 4 |
| qwen4exp | 23 | 23 | 2 |
| nemoexp | 96 | 96 | 32 |
| oxq2h | 9 | 9 | 2 |
| int8-gemm | 40 | 40 | 4 |

For each target toolchain, build the library tests with `cargo test --locked --lib --target aarch64-unknown-linux-gnu --no-run` and the five package selections above. Run the resulting test executables under QEMU with these space-separated substring filters. OXQ2H and INT8 used the full enabled library suite.

```text
kernels_sys  oxq3p wave minicpm5 wide q4k q6k vl_ pf_tile tsunami
qwen4exp     ffi:: fitq_engine::qsa:: dense_replay repack_dense v0517_pf_expert v0518_qsa_position
nemoexp      vq:: stq:: graph::dsa:: graph::mixer_tests:: graph::reflect graph::ordered_gdp q4:: q4_sparse:: q5_planes:: weights::batch:: weights::native weights::verify_rows graph::mixer_channels q5:: q8:: mxfp4:: mtp:: native_ fp8_e4m3 hc_ quant32
```

### Additional Qwen checks

A broader exploratory GCC run exposed eight failures outside the selected kernel suite. All eight reproduced with the same compiler, ggml libraries and QEMU on the Round 7 baseline. Six FitQ tests returned OS error 38 (function not implemented). These included the SVD header probe, three engine tests and two PLE tests. No I/O compatibility fallback was added.

The other two tests, `attn_prefetch_folded_prediction_with_unfused_attention` and `attn_prefetch_full_logit_parity`, failed when run concurrently in one process. The affected logits varied by run. With `OMP_NUM_THREADS=2`, both passed with `--test-threads 1` and failed with `--test-threads 2` on the GCC baseline and both Round 8 builds. Each test still exercises its internal worker count. The cause remains unresolved. These results preclude a claim of full-crate parity under concurrent testing.

Host gates used Rust 1.100.1. Workspace formatting, locked all-target Clippy with warnings denied, two environment tests and 25 server startup tests passed. The tracked-tree scan reported zero findings.

## Generated code

Static counts use GNU objdump disassembly of the GCC objects, from each named symbol to the next blank line, excluding NOP padding. The stack columns count instructions with an explicit SP base, including ABI saves and restores. Indirect accesses through other registers are excluded. A paired transfer counts once.

| Symbol | Instructions before | After | SP before | After |
| --- | ---: | ---: | ---: | ---: |
| `oxe_w7_q6_m8_mm` | 1,083 | 1,081 | 10 | 8 |
| `oxe_w7_q6_m6_dot` | 351 | 325 | 42 | 10 |
| `oxe_oxq3p_four` | 345 | 370 | 32 | 8 |
| `oxe_oxq3p_eight` | 551 | 372 | 64 | 8 |
| `oxe_wide6_2` | 508 | 508 | 10 | 8 |
| `oxe_wide6_3` | 672 | 667 | 12 | 8 |
| `oxe_wide6_4` | 672 | 667 | 12 | 8 |

The following are dynamic counts derived from loop bounds. They describe loads and stores issued by the instructions, independent of cache residency.

- At 24 rows the WY solve previously read 276 preceding D rows of 256 bytes each. Four-row tiles read 0 + 4 + 8 + 12 + 16 + 20 rows across all column strips. D reads fall from 70,656 to 15,360 bytes (69 to 15 KiB). This excludes RHS and coefficient loads. The proposed 6 KiB target was not reached.
- At 256 rows the reflection loop issues 256 diff pair loads, down from 2,048. The four query vectors in QK replace 16 scalar loads per four steps. Independent products retain the original addition order.
- LUT4 removes a 32-byte load and store per pair per K=256 block for 5–8 pairs. Two passes over the weights share one packed activation. Wide Q6 revisits activations. MiniCPM5 removes a 256-byte scale buffer and decodes the live record per row pair. OXQ3P uses four-row tiles and a 64-byte ABI frame.
- Linux signed INT8 uses SMMLA with register accumulators. The scaled path runs two 4×8 passes. Neither reduction loop accesses the stack. Stack argument loads are outside the loops. The Apple dual-variant build retains its existing C path.

## Numerical constraints and remaining traffic

- Two four-dot integer chains replace eight dependent dots. Q5 masks stay live across blocks. Q8 reconstructs the scale via a binary64 reciprocal product and rounds to binary32. Quant32 handles finite zero and tiny peaks directly. It retains division by the rounded scale where required and returns non-finite inputs to the existing caller.
- The MTP and HC floating-point sums keep their original order. Reassociating even three binary32 inputs can change bits. For example, adding 1 to 16,777,216 and then subtracting 16,777,216 yields 0. Cancelling the two large terms first yields 1.
- OXQ2H keeps panel sums vectorized and uses NEON for the block transform and quantization. Per-block scales still require separate conversions. The existing 16-block panel format shares scales.
- VQ W1 rates 3 and 4 retain FP folds in registers. Other rates need the registers for codebooks. Sparse W2 factors are precomputed per column. STQ advances across different outputs and retains the required destination updates. MXFP4 holds the first eight outputs of the first hot lane across the selected neurons. Other lanes and cold paths still update memory.
- Streaming hints and non-temporal pairs apply selectively to weight streams. Sparse Q4 uses keep hints for hot columns. Single-token Q8 uses temporal loads. Sparse MXFP4 neuron reads and short OXQ2H blocks omit the 1,024-byte lookahead. Reused activation and state data keep temporal access. Narrow records retain bounded loads.
