# Qwen4 CPU hot paths and four-stream residual updates

## Changes in hc_post.S

The DFlash tap in `fg_hc_post_op` previously traversed four residual
streams separately and read back all four outputs to form the mean.
For each feature the new tap loads one block value and four residuals,
saving three repeated block loads and four output reloads (28 bytes of
logical loads per feature). This counts instructions' payloads, not DRAM
traffic. The tap uses the original pairwise sum before scaling by 0.25.

In `fg_hc_post_ffn_op` the shared expert is still accumulated into the
routed output with one FP32 FMA, then injected into four residuals with
four independent FMAs. The kernel processes eight features per iteration.
The previous token partition left all but one worker idle at T=1.
Both paths now divide short batches in 32-feature stripes. For example,
T=2, width 2560 and 12 workers give 160 stripes, 13 or 14 per worker.
Boundaries are 128 bytes apart, but an unaligned tensor base may still
share cache lines. Splitting a token repeats the four scalar sigmoid
evaluations on each participating worker. Measure this cost on hardware.

Both kernels follow the existing assembly switch. Building or running with
`OXE_ASM_KERNELS=off` selects the previous implementation. They require
four streams, contiguous residual rows and widths divisible by 32.
Untapped residual updates and batches that start before the capture
window keep their existing loops. Fused post-normalization nodes bypass
these two operators. No extra tensor buffers or synchronization are used.

## Other paths inspected

| Path | Existing implementation and remaining limits |
| --- | --- |
| DeltaNet and WY | `oxe_gdn_qsa_asm.S` and `wave8.S` cover specialized 128-wide recurrence and state updates. The chunked WY path in `flash_graph.cpp` uses a register-blocked NEON triangular solve. Intermediate snapshots can require transposition. Reordering the recurrence would change rounding. |
| Dense decode and T=2–6 verification | Repacked Q4_K and Q6_K have wide GEMV dispatch. Q5_K and Q8_0 have repacked GEMV and GEMM entries. In `flash_mtp.inc::mm_cols_op` the general strict loop calls one production dot per row per column, potentially rereading the same row T times. Each worker also packs its own columns. Selected head rows can differ per lane. Replacing the single-column fold with a two-row I8MM fold requires separate parity evidence. |
| IQ4_XS and sparse MoE | The decode, four- and eight-lane IQ4_XS files and `pf_lut4.S` already use SDOT or SMMLA on supported layouts. `wave9.S` handles full expert-combine tiles, with NEON tails. Preserve the zero-weight skip and separate multiply/add in that reduction. The FFN residual kernel starts after this reduction. |
| RMSNorm and quantization | `fg_rms_norm_mul_op` retains a double-precision sum. HC injection already fuses scale, quantization and projection for Q8_0. Its block scale division by 127 and reciprocal affect nearest-even quantization. A reciprocal estimate can change integer codes. |
| RoPE and SwiGLU | Multi-position rotation delegates to `ggml_rope_multi`. The resident repacked FFN can fuse gate/up work, while the generic path still materializes gate, up and activation rows before down projection. Changing exponential or angle approximations needs independent strict checks. |
| LM head | The plane top-k branch checks Q6_K, K=2048 and **248320** rows. It cannot be assumed to accelerate a 262144-row vocabulary. Multi-lane shared unpack, greedy witnesses, sampled ranks and full-logit requests have distinct dispatch conditions. |

## Validation scope

The AArch64 unit test compares both leaves against scalar FP32 fused
multiply-add and checks stripe guards bitwise. The Linux test ran under
QEMU. Both ELF and Mach-O objects assembled. An isolated emulation check
with synthetic tensor descriptors and a substitute exponential exercised
worker partitioning for T=1–6 and 13. These checks do not measure latency.
For native comparison, run the same graph with assembly enabled and
disabled, checking which fused nodes execute, comparing tapped states and
logits bitwise, and recording per-node time at fixed thread counts.
The global assembly switch also changes other kernels, so isolate the
two operators before attributing end-to-end changes.
