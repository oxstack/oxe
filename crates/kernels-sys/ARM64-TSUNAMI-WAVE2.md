# ARM64 Assembly Tsunami Wave 2

Wave 2 adds 17 AAPCS64 leaf entry points in `csrc/oxe_wave2.S`. The default
little-endian AArch64 Linux build selects them. Set `OXE_ASM_KERNELS=off`
for the C and NEON paths. The assembly and its call sites also honor
`NO_ASM_KERNELS`. The build still uses the project's Armv8.6-A target.

## Dispatch and numerical contract

The selection comes from inspecting the decode and prefill call paths on
`ddadd59`. The packed Q4_K, Q6_K and Q8_0 lane kernels already have assembly.
Activation packing scales with the number of input rows, attention with the
number of cached positions, and the final reduction with vocabulary size.
Model configuration determines which of these paths run. QEMU timings cannot
rank bottlenecks on Oryon or establish end-to-end throughput.

| Work | Entry points | Exactness and scope |
| --- | --- | --- |
| Quantization | `quantize_row_q8_0`, `oxe_w2_q8k`, `oxe_w2_rms_q8k` | Four-way absolute maxima. Q8_0 holds 32 inputs in registers, divides twice and uses FCVTNS after a rounded multiply. Q8_K selects the first signed maximum, adds the rounding bias with FMLA and sums each 16-byte group with SADDLV. |
| Row-major dots | `ggml_vec_dot_q4_K_q8_K_generic`, `ggml_vec_dot_q6_K_q8_K_generic`, `ggml_vec_dot_q8_0_q8_0_generic` | Q4_K and Q6_K preserve eight groups and the ordered scalar fold. Q4_K subtracts the minimum term per block. Q8_0 uses two SDOTs and one fused update per block. |
| Decode QK | `oxe_w2_qk1` through `oxe_w2_qk4` | Four positions per tile, one to four queries, paired loads and L1 prefetch. Process 1–7 query columns in groups of up to four. Retain the existing row tail and wide SMMLA dispatch. |
| Dense weighted V | `oxe_w2_pv4`, `oxe_w2_pv8` | 16 dimensions × 4 columns or 8 × 8. Keep 16 FP32 accumulators live and fold in position order. FP16 probabilities and block scales multiply exactly in FP32. Sparse indexed and lossy integer paths are unchanged. |
| Row operations | `oxe_w2_rms`, `oxe_w2_rope`, `oxe_w2_silu`, `oxe_w2_soft_exp`, `oxe_w2_top1` | Round squares in FP32, then add serially in FP64. Preserve RoPE contraction, the vendored vector exponential polynomial and large-exponent split, and pairwise FP32 softmax sums accumulated in FP64. Scalar tails retain libm behavior. Tied or unordered maxima defer to the caller's original comparison rules. |

`csrc/oxe_quants.c` includes the generated C subset with four private reference
names when assembly is enabled. The original source in `vendor/ggml-subset`
stays unchanged. The Q8_K oracle is the production ARM shim, including its
zero-block sums and fused rounding. FCVTZS truncates and would give wrong
halfway results.

Two optional crate APIs avoid full intermediate outputs.

* `ops::rms_norm_mul_q8k` takes one 256-float scratch block. It collects
  maxima while multiplying normalized inputs by weights, then reuses the
  Q8_K pack loop.
* `gemv_lanes_top1` takes repacked weights, one to 16 quantized activation
  rows and 256 floats of caller scratch per lane. It reduces each output tile
  before reuse and keeps the first maximum across tiles. Use it for greedy
  selection when the full logits are unnecessary. The existing argsort API
  keeps its own sort order for ties.

The engine outside this crate has not been changed to call the new APIs.
Existing quantizer, row-dot, attention and row-operation callers get the
new dispatch through their existing symbols.

## Reproduction

From the repository root, point `ARM` at the extracted Arm GNU Linux bundle.
Use a temporary filesystem with room for compiler intermediates and binary
transcripts. The script prints the output directory.

```sh
export ARM=/tmp/oxe-arm14
export QEMU=qemu-aarch64-static
mkdir -p target/wave2-tmp
TMPDIR="$PWD/target/wave2-tmp" crates/kernels-sys/tests/asm_tsunami_wave2.sh
```

The harness builds the production translation units at `-O3 -fno-fast-math`
with GCC and Clang and links a common deterministic driver. It excludes
unrelated packed lane templates from this standalone build. For each compiler
it compares the complete output with and without assembly using `cmp`.
It checks the disabled assembly object has no code and scans all enabled
`objdump -d` instructions for stack registers and calls. This check covers the
entire leaf functions, including the shared quantization loop. C++ dispatchers
and caller-owned output tiles are outside the spill count.

The input includes 1,048,576 values per quantizer, every signed-maximum
position, half-integers, zero and subnormal blocks, widths 0–129 and larger
tails through 152,065, masked softmax, tied winners, 0–32 block dots, strided
QK and partial PV columns, and dense 8,192- and 262,144-position KV scans.
The long scans use 32-dimensional synthetic rows. The script reports
emulated nanoseconds per call to stderr separately from parity data.

For the packed head and fused RMS test, configure Cargo for the same cross
toolchain and QEMU runner, then run both modes.

```sh
export PATH="$ARM/bin:$PATH"
export CC_aarch64_unknown_linux_gnu=aarch64-none-linux-gnu-gcc
export CXX_aarch64_unknown_linux_gnu=aarch64-none-linux-gnu-g++
export AR_aarch64_unknown_linux_gnu=aarch64-none-linux-gnu-ar
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-none-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="$QEMU -cpu max -L $ARM/aarch64-none-linux-gnu/libc"
cargo test --locked --target aarch64-unknown-linux-gnu -p kernels-sys --lib wave2_fused_head_and_rms
OXE_ASM_KERNELS=off cargo test --locked --target aarch64-unknown-linux-gnu -p kernels-sys --lib wave2_fused_head_and_rms
```

## Verification on x86_64

With QEMU 11.1.3 `-cpu max` (dotprod and i8mm), GCC 14.3.1 and Clang
23.1.5 produced identical 15,792,010-byte transcripts in all four builds.
The SHA-256 was
`3078d50129afecb683e8c3bd2db16a02e17bb87605834bcb3d59a05d469b446d`.
Both disassemblies contained 17 entry points, zero stack accesses and zero
calls. The disabled objects contained no instructions.

The harness also compared 4,095 blocks with GCC's baseline
`quantize_row_q8_K_ref`, starting with zeroed sums for the zero block.
It excluded one deliberate reciprocal overflow from this scalar comparison
because the scalar reference narrows out-of-range integers differently.
The ARM on/off comparison includes that block and the special-value cases.

The Cargo fused test passed in both modes. It checks Q4_K, Q6_K and Q8_0
at K = 512 over 1–16 lanes, including a final partial tile and all-zero
weights. The enabled build also passed the selected packed-lane, Q8 attention,
sparse PV and quantization regression tests. These are synthetic kernel checks.
No model-level or Snapdragon speed measurements were taken.
