# Ordered router and MoE prefill on ARM64

## Work distribution

The Linux CPU prefill router already distributed expert columns through
`pf_dense`. Its inner loop called `oxe_vec_dot_f32` once per token and
expert. Eight-column units now expose 20 tasks for 160 experts. Within each
4 × 8 tile the assembly completes four token results per expert, keeping
16 independent partial sums per result in registers. Decode and the last
one to three tokens use four experts per call.

At load time, the engine checks every low word before caching a router's
upper words. The cache holds at most 32 MiB of payload per engine. For
27 matrices of 160 × 2048 this costs 16.875 MiB if all qualify. The original
weights remain available. A single nonzero low word, insufficient budget
or a failed allocation selects full-width assembly for that matrix.
`shll` restores the exact FP32 bits. Both kernels use FP32 activations and
the same FMA chains and pairwise fold as GGML.

Even BF16 activations cannot generally use sequential `bfmmla` for strict
routing. With unit weights and nonzero entries 1, −1 and 2⁻²⁶ at offsets
0, 4 and 8, GGML rounds 1 + 2⁻²⁶ before cancellation and returns zero.
Accumulating four-element blocks cancels the first two terms first and
retains 2⁻²⁶. The Linux BF16 test executes that counterexample.

For MoE input, each worker owns contiguous token rows or aligned pairs
within complete 32-row tiles. Workers also own disjoint staging slots.
Unpack assigns a complete token to one worker and retains the existing
wave and slot order. The half and float paths both round the product
before addition. Error publication, preflight finite checks on subsequent
waves and the RPC barriers remain in place.

## Why attention hashes can differ

In the dual pipeline, `OXE_NPU_ATTN=only` sends all eligible query rows to
HMX. With dual Vulkan attention available, `auto` can select the hybrid
plan, assigning some rows to Adreno or the CPU. Without it, automatic
selection can instead give HMX every row. Check actual dispatch counts
before comparing hashes.

On Hexagon v73, `npu/oxn/dsp/oxn_attn.c` normally folds scale × log₂(e)
into a half-precision QK bias, uses an integer exp₂ approximation and
merges blocks with Vqf32 output accumulation. The gated epilogue and
FP16 output introduce further rounding boundaries. The CPU and Vulkan
paths need not round at these points. Any changed logit bit can change
the digest. A digest alone cannot identify the first differing operation.

The emulated test disables the attention capability for its CPU-attention
baseline while retaining other accelerator operations. It compares all
64 logits for a two-layer gated GQA-16 fixture with FP16 KV. The emulator
reads half inputs, computes softmax and the value sum in FP32, applies the
gate and rounds the output to half. The forced hybrid split exercises the
scheduler without requiring a GPU. These results measure emulation only.

Linux ARM64 under QEMU produced the following per-chunk measurements.
KL uses natural logs and the CPU-attention distribution as the reference.
The top token matched for every row in this table.

| Plan | Prefix + new tokens | Max absolute logit error | Cosine | KL |
| --- | --- | ---: | ---: | ---: |
| Only | 0 + 256 | 0.003574312 | 0.9999977161 | 0.0000011960 |
| Only | 256 + 64 | 0.005589336 | 0.9999946614 | 0.0000024332 |
| Hybrid | 0 + 256 | 0.001815222 | 0.9999991900 | 0.0000004331 |
| Hybrid | 256 + 64 | 0.007450521 | 0.9999926360 | 0.0000030943 |

## Reproduction

Run on Linux ARM64 or with an AArch64 Cargo runner. The assembly switch
is read at build time.

```sh
for mode in off on; do
    export OXE_ASM_KERNELS="$mode"
    cargo test --locked -p kernels-sys --lib glue::
    cargo test --locked -p model --features npu-prefill --lib -- \
        glue_layout_bits v0518_fused_moe_unpack w9_1_moe_gather_rows \
        minicpm5_determinism_prefill minicpm5_moe_fused \
        v0514_t2_npu_attn_minicpm5 --nocapture
done
```

The two builds check identical deterministic references. Compare cold
4096-token traces on the same device, model and placement for latency.
The router trace includes normalization and route selection. The packing
span includes cold weight staging. Emulator timing cannot verify either
speed target.
