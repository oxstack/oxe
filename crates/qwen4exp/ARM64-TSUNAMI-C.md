# Qwen4 prefill tiles on AArch64

The [native Oryon results](../../docs/lab-notes/ARM64-TSUNAMI-ORYON.md)
cover the current fused 4×4 QK kernel. The 2×2 schedule and instruction
counts below are from the original cross-compiler audit.

The audit used base `668cadf`, Arm GNU GCC 14.3.1, Clang 23.1.5,
`aarch64-none-linux-gnu-objdump -dC` 2.44 and QEMU 11.1.3 on x86-64.
Both compilers targeted `-O3 -DNDEBUG -march=armv8.4-a+i8mm+dotprod+fp16`.
The C kernels also used `-ffp-contract=off -fno-fast-math`. GCC 14 lacks
the Oryon CPU name. The C++ audit used the vendored Flash headers.
The expert C objects additionally compiled with the build.rs ISA flags
on both compilers, and the attention object compiled with Clang's
`-mcpu=oryon-1+rng+crc+nopauth+dotprod+i8mm+nosve+nosme`.

## Loop selection and arithmetic

- `pf_expert_down.c` had the largest recurring spill cost. Hold both
  IQ4_NL dot sets, multiply B, fuse A into that rounded product, then
  add to the running sum. The next pair's weights get a prefetch hint.
- `pf_expert_iq4xs.c` and `pf_expert_iq3s.c` share the 8×4 subblock
  loop in `pf_kernels.c`. `pf_expert.c` uses 16×2. Both use the same
  8-token × 4-row tile. Load two steps of W together, keep eight int32
  sums and eight FP32 sums live, and fold once per 256 codes. Only
  fused, stride-four calls with these shapes enter assembly. The short
  IQ4_XS and IQ3_S paths have format-specific TBL/SDOT loops. The
  separate IQ3_XXS tile in `pf_expert_iq3.c` has an alternating float
  fold and no direct SP accesses in its 32-SMMLA loop on either compiler.
- In `pf_attn.cpp` the main three-head P.V loop had zero direct stack
  accesses. The Q.K score loop spilled in Clang's later passes. Four
  2×2 quadrants now keep all four FP16 chains per dot in registers.
  Each combines (0+2)+(1+3) before conversion and the original FP32
  pairwise reduction. This doubles input bytes loaded by the score tile
  but removes the intermediate 4×16 vector array. Measure on silicon
  to assess L1 bandwidth and multi-register load throughput.

The expert C build uses the existing `QWEN4_LUT4_ASM` define.
The separate C++ build does not receive that define. Little-endian
AArch64 with I8MM and vector FP16 selects the score assembly unless
compiled with `-DPF_ATTN_INTRINSICS`. The standalone script sets both
switches explicitly for each variant.

## Static disassembly

Counts cover the backward branch target through the branch inclusive
in the full translation units, without test wrappers. Stack counts
are direct SP-relative store/load instructions, counting a pair once.
They include any scalar spills. The score row sums four passes over 32
dimensions for 16 scores. GCC repeats one 28-instruction loop four times.
Clang emits 28, 30, 30 and 34 instructions. Assembly uses 4 × 22.

| Loop | GCC instructions | GCC stores/loads | Clang instructions | Clang stores/loads |
|---|---:|---:|---:|---:|
| IQ4_NL pair | 286 → 169 | 32/28 → 0/0 | 201 → 169 | 1/1 → 0/0 |
| 8×4 subblock | 70 → 61 | 0/0 → 0/0 | 70 → 61 | 0/0 → 0/0 |
| 16×2 subblock | 48 → 42 | 0/0 → 0/0 | 48 → 42 | 0/0 → 0/0 |
| Q.K per 32 | 112 → 88 | 0/0 → 0/0 | 122 → 88 | 4/4 → 0/0 |

## Reproduction

Run from the repository root with the cross toolchain, Clang and
`qemu-aarch64-static` on PATH. Override `TRIPLE` or `QEMU` if needed.
The script needs no model weights or ggml-prod archive.

```sh
crates/qwen4exp/tests/tsunami_c_ab.sh qemu
# Native Linux Snapdragon, pin to a chosen performance core
taskset -c 0 crates/qwen4exp/tests/tsunami_c_ab.sh native 100000
CC=clang taskset -c 0 crates/qwen4exp/tests/tsunami_c_ab.sh native 100000
```

All four QEMU `-cpu max` runs matched byte for byte, SHA-256
`b04a79a66f10be752b631d379ad22e7f5eeedf8bc9014347cd156f3fbf5a91e5`.
The 128 deterministic trials cover randomized packed codes, signed
scales, signed zero, FP16 and FP32 subnormals, zero and odd trip counts,
padded token lanes, repeated attention rows/columns and DK 0 through 512
in supported multiples of 32. The two-level tests also check the scalar
oracle, including stride-seven and unfused fallbacks. Eight additional
cases run real Q8_0 packing and IQ4_NL row projection with NULL tail
destinations. This is a kernel comparison, with no model-level run.

The trace counts one call per shape including ABI setup, wrappers and
stores. QEMU ran with `-one-insn-per-tb -d exec,nochain` filtered by
symbol address. The script checks the dynamic SMMLA and FMLA totals.
The numbers below are guest instructions. Native throughput remains
unmeasured. The native script first checks parity, then prints hot-tile
ns/call in off/on/on/off order.

| Tile | GCC instructions (delta) | GCC SP ops | Clang instructions (delta) | Clang SP ops |
|---|---:|---:|---:|---:|
| IQ4_NL K640 | 3063 → 1721 (−1342) | 797 → 8 | 1934 → 1720 (−214) | 48 → 8 |
| 8×4 K2048 | 5085 → 4302 (−783) | 50 → 10 | 4918 → 4304 (−614) | 12 → 12 |
| 16×2 K2048 | 6748 → 5777 (−971) | 50 → 10 | 6579 → 5779 (−800) | 12 → 12 |
| Q.K DK256 | 1222 → 924 (−298) | 33 → 8 | 1451 → 916 (−535) | 191 → 8 |
