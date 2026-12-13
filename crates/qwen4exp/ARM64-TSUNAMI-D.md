# Qwen4-35B-A3B ARM64 decode and QSA

## Scope and dispatch

The 35B graph selects the NEON P3 path with `b3->param = 1` when tracing is disabled.
For one linear token without saved convolution input, the new kernel updates
the three history floats per channel and computes the four-tap convolution
and SiLU for a 128-channel head. Two four-channel groups run together.
The initial multiply, three FMAs, clamping, polynomial and two reciprocal
refinements follow the intrinsics. Tree, saved-input and multi-token paths
retain their original loops. The recurrent matrix operation remains in
`fg_gdn_x4_op` in `flash_graph.cpp`.

Union-pool QSA handles grouped queries during prefill, including long-context
runs. For each active 16-column panel the kernel computes the shared-key PV
product in eight-channel tiles. Each selected eight-key block gets one bit.
Each 32-key half begins with FMUL on the first selected key, then accumulates
in key order with FP16 FMLA by lane. All 16 vectors remain in registers across
skipped blocks. The existing FP32 rescale and folds still consume the two
halves in order. The selector, QK scores, V packing, padding, solo keys and
single-query attention are unchanged.

On little-endian Linux AArch64 the graph checks a weak reference to the hidden
`pf_lut4_decode` symbol. The existing build switch only reaches the PF archive.
Building with `OXE_ASM_KERNELS=off` omits that symbol, so the graph uses the
intrinsics. A link that omits the LUT4 backend also selects the fallback.
The graph additionally honors `OXE_ASM_KERNELS=off` at first use in a process.
The PV kernel requires FP16 vector arithmetic.

## Audit

Base `668cadf`. GCC 14.3.1 and Clang 23.1.5 compiled the full
`flash_graph.cpp` translation unit before and after with the vendored
ggml-flash headers, C++17, `-O3 -DNDEBUG -fopenmp -g1` and
`-march=armv8.4-a+i8mm+dotprod+fp16+bf16`. The graph needs BF16 declarations
elsewhere. Both tested kernels build without BF16. GNU
`aarch64-linux-gnu-objdump -dC` 2.44 showed these baseline counts in the
named function bodies, excluding separately emitted helpers. Each cell gives
static instructions / direct SP-relative LDR, STR, LDP or STP of Q registers.

| Function | GCC | Clang |
|---|---:|---:|
| fuse_gdn_pre_op | 2690 / 4 | 2290 / 17 |
| fuse_attn_pre_op | 1461 / 0 | 1224 / 0 |
| fuse_attn_post_op | 582 / 0 | 394 / 8 |
| fuse_router_op | 1358 / 0 | 300 / 0 |
| fuse_shexp_combine_op | 920 / 0 | 810 / 0 |
| fuse_hc_mix_op | 4228 / 0 | 2760 / 8 |
| qwen4_attention_qsa_union | 4350 / 274 | 4737 / 455 |

PV had repeated stack traffic around the FP16 products. P3 executes across
all 64 Q/K/V heads per linear layer and had a serial sigmoid chain and
per-group control overhead. These were the two targets. Keeping both paths
in the graph costs code space. The final GDN function has 2812 / 6 and
2403 / 5 respectively, and union QSA has 4786 / 574 and 5131 / 455.
Static totals include the fallback and all branches.

## Bit comparisons and traces

The standalone test extracts the source loops and math helpers, compiles
both choices with `-O3 -march=armv8.4-a+i8mm+dotprod+fp16`, and checks
link-time and runtime dispatch separately. QEMU 7.2.22 `-cpu max` passed
640 heads and 640 panels per compiler with zero differing bytes (0 ULP).
Checks include updated state, both output destinations, signed zeros,
negative values, FP32 and FP16 subnormals, randomized finite inputs, all
256 block masks with and without rescaling, and padded lengths 1 through 64.

The trace joins single-instruction guest PCs to disassembly. GDN uses one
128-channel head. PV uses 64 selected keys, rescaling, 16 columns and 256
channels. Inner counts cover eight channels, so GDN uses two original trips
versus one assembly trip. PV includes both halves and the FP32 fold. Distinct
PCs count only instructions reached in one trip, including called helpers.
SP counts are direct stack store/load instructions, counting pairs once.
They include local arrays and exclude accesses through other base registers.

| Kernel | Inner instructions | Distinct PCs per trip | Inner SP stores/loads | Whole wrapper instructions | Delta |
|---|---:|---:|---:|---:|---:|
| GCC GDN | 82 → 76 | 41 → 76 | 0/0 → 0/0 | 1344 → 1231 | −8.41% |
| Clang GDN | 114 → 76 | 57 → 76 | 0/0 → 0/0 | 1859 → 1231 | −33.78% |
| GCC PV | 2227 → 1424 | 1257 → 326 | 32/53 → 0/16 | 71310 → 45649 | −35.99% |
| Clang PV | 2168 → 1407 | 968 → 309 | 50/100 → 0/16 | 69428 → 45117 | −35.02% |

Within the two live FP16 accumulation intervals (first through last product
of each half), direct SP spill/reload counts fell from 14/16 for GCC and
40/56 for Clang to 0/0 for both. The assembly explicitly writes eight
register pairs per completed half through an output pointer for the FP32
fold. Those stores are outside the accumulation intervals.

These are kernel-level guest instruction counts. No Snapdragon throughput,
full-model parity or end-to-end 1M-token context measurement was made.

## Reproduce

From this directory, use an AArch64 Linux toolchain with static C++ libraries
and GNU binutils. Set the Clang sysroot and linker for the local installation.

```sh
CXX=aarch64-linux-gnu-g++ QEMU=qemu-aarch64 tests/tsunami_d_ab.sh
CXX='clang++ --target=aarch64-linux-gnu --gcc-toolchain=/usr' QEMU=qemu-aarch64 tests/tsunami_d_ab.sh
```

`OBJDUMP` overrides `aarch64-linux-gnu-objdump`. On Snapdragon Linux, choose
an available core and run the same script without QEMU. It checks parity
first and prints eight alternating-order timing pairs in ns per head and
per panel. Keep power mode and CPU affinity fixed across runs.

```sh
CXX=g++ taskset -c 4 tests/tsunami_d_ab.sh
CXX=clang++ taskset -c 4 tests/tsunami_d_ab.sh
```
