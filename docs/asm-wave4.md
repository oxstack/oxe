# Oryon fused kernels

The ten Wave 4 leaves are built into the Wave 2 translation unit on little-endian
AArch64 Linux. This keeps the exponential polynomial, Q8 packing, and RMS
reduction definitions shared. `OXE_ASM_KERNELS=off` at build time disables
assembly. In an enabled build the first Rust dispatch also checks the switch.
Use separate builds for a full differential run.

## Intermediate buffer audit

The table follows the CPU data flow in `engine.rs` and `engine/` through the
kernel shims. It describes source-level accesses. Cache residency and traffic
at the memory controller require measurement on the target CPU.

| Producer and consumer | Buffer lifetime and decision |
| --- | --- |
| Embedding, recurrent/attention mixer, FFN residual | `xin`, `x`, `x1`, `x2` survive phase barriers. Dense CPU prefill can move the mixer add to the first RMS pass on whole groups in non-final layers. It updates `x1` once, preserving the FFN skip input. Final-layer cropping and replay keep the original add. |
| RMSNorm and input projection | `pf_norm_act` packs four rows directly to `act_k` when all consumers use Q8_K. Partial groups use row packing. `norm_lanes` processes four independent verify inputs with four ordered FP64 reductions, then writes the lane GEMV buffers. The single-row path handles remainders. Float routing, mixed activation types, tracing, float reference and NPU input can require `xn`. |
| Dense and expert gate/up projections | `shg/shu` and `g/u` straddle projection work units. The next pass combines SiLU, multiply, absmax and packing. It omits the full `shh` or routed activation row for eligible CPU work. Dense and shared prefill groups use GEMM layout. Routed experts use row layout before expert grouping in the MMID tiles. Decode and verify use complete Q8_K blocks. Shared decode and hybrid expert splits at eight channels can cross a block boundary, so they still exchange floats across the barrier. |
| Router to expert selection | Unbiased normalized softmax uses the existing thread scratch for exponentials. Rank the rounded probabilities while scaling, retain only selected weights and indices, and renormalize in descending order. Ties affecting the selected set and unordered comparisons retry the original path. Bias, sigmoid, trace and unnormalized weights retain the original logic. Pruning and final scaling stay downstream. |
| Recurrent projection to convolution and delta rule | `qkv`, `conv`, `alpha/beta`, `gate/beta_s`, `delta` and state have temporal or cross-head dependencies. Once the delta rule produces `gdn_out`, weighted RMS and SiLU(z) multiply directly into `o`, skipping `tmpn` and `zs`. When prefill overlaps z projection, the later gate can instead feed the Q8_K packer directly. |
| Query and key projection to cache | Whole rotated groups go directly to F16 or Q8_0. NeoX keeps both halves of 32 pairs live for the two Q8_0 scales. Interleaved RoPE rounds both products separately. Unrotated suffixes use existing converters. Q can also emit its float mirror for attention and Q8 queries. Local K8 attention retains the exact cache bytes and reconstructs the rounded key. V uses its independent transpose or quantizer. |
| Attention scores, normalization and V | `kq`, masks, probabilities, tree rows, `aout`, gate values and position-blocked accumulators have causal masking, rounding or multi-column reuse. `fattn`, `pfattn`, `oxe_pfa2x` and `oxe_pfg` already tile scores and partial results. Preserve their chunk boundaries and merge order. `kv8` dequant buffers and `long_ctx` bounding boxes serve multiple reads and separate cache lifetimes. |
| Output projection and expert reduction | `o`, `o_local`, `dn/sdn`, `epart`, `dtmp` and projection scratch feed different worker partitions or ordered sums. Keep residual and expert combine order. MTP concatenation, hidden taps, output normalization and LM head remain independent. |
| Kernel internals | `oxe_shim`, `oxe_quants`, `oxe_native_quant`, the VL and prefill tile includes and `oxe_ops` expose distinct row, interleaved, dequant and dot layouts. Integer block sums and partial dot accumulators are part of those contracts. The ISA roof benchmark is outside the inference path. |

A Q8_K block requires a signed maximum over 256 floats before conversion.
Each fused producer reuses one 1 KiB caller tile for this dependency. The
tile is explicit scratch, with no stack accesses in the assembly. GEMM rounds
the product before nearest-even conversion. GEMV uses the existing contracted
mantissa extraction. Neither path substitutes the other's rounding rule.

## Reproduction

On Snapdragon X Elite or X Plus with GCC and binutils, run
`crates/kernels-sys/tests/asm_wave4_fused.sh 500`. Pin the script to a
chosen core with `taskset -c` when comparing runs. It prints nanoseconds per
call for each build and compares binary results. These are single-core kernel
timings. On an x86 host set `ARM` to an Arm GNU toolchain root or install
the `aarch64-linux-gnu` cross tools. The runner defaults to
`qemu-aarch64-static -cpu max` and skips timings.

For engine parity, use the repository Rust target flags and a configured
AArch64 linker and runner when cross compiling. The test uses synthetic
dense, Qwen MoE and MiniCPM5 models, F16 and KV8 caches, two prefill chunks,
one committed decode step and independent verify runs at widths 1 through 16.

```bash
set -euo pipefail
for mode in off on; do
    OXE_ASM_KERNELS=$mode cargo test --locked --target aarch64-unknown-linux-gnu \
        -p model --lib wave4_engine_transcript -- --nocapture \
        | grep -o 'wave4 .*' > "target/wave4-$mode.txt"
    test "$(wc -l < "target/wave4-$mode.txt")" -eq 828
done
cmp target/wave4-{off,on}.txt
```

Each record contains the greedy token and all logit bit patterns. QEMU can
check these outputs and execute i8mm and dot-product instructions. Native
Oryon timings are necessary to establish a speedup.
