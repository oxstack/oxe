# Wave 3 recurrent, selector and draft loops

Little-endian AArch64 Linux builds enable these kernels by default. Set
`OXE_ASM_KERNELS=off` before starting the process to bypass the Wave 3
entry points. Set it before compiling to disable the previous waves too.

## Numerical contract

* GDN uses four contiguous rows of 128 floats. Decay rounds before the
  key dot, each row folds columns as `(0+2)+(1+3)`, and the journal holds
  the rounded beta-scaled delta. Replay keeps four rows by 16 columns
  live through the accepted path. Deferred seed writes both destinations.
  The planar four-tap convolution uses the graph sigmoid polynomial and
  two reciprocal refinements. The Q/K reduction retains eight FP64 chains.
* QSA keeps four independent pool scores in flight. A single lane widens
  binary16 keys in registers. Multiple lanes share a widened tile. The
  optional `Query::Q8_0` input stores four GGML blocks per head, each with
  a little-endian half scale and 32 signed bytes. The graph still supplies
  F16 or F32. The bound uses the same FMA order and pairwise reduction as
  scoring, including the choice of the high endpoint for negative zero.
* Draft Q/K normalization keeps the ordered FP64 sum of FP32 squares.
  NeoX rounds the cosine products first, matching Wave 2. Full-vector
  fallback uses explicit NEON to keep GCC from contracting the opposite
  product. Interleaved RoPE rounds both products. Eight-gate SwiGLU shares
  Wave 2's exponential polynomial. Four-row Q8_K packing uses a rounded
  product and nearest-even conversion, with the first signed maximum
  determining the scale. Single-row packing retains the earlier FMA rule.

## Reproduction

Run the two model-free checks from the repository root. The first covers
depths 1 through 16. The second exercises 30 layers with 32 value heads.
Both check the disassembly for stack references and calls. On a native
Oryon host omit the three cross-tool options.

```sh
for size in "" --full; do
    python3 tools/tsunami4/wave3.py $size --cxx aarch64-linux-gnu-g++ \
        --objdump aarch64-linux-gnu-objdump --qemu qemu-aarch64
done
```

With the production ggml archive configured, run the Rust comparisons
on AArch64. Cross builds also need a target linker, a QEMU runner and
the matching cross binutils for the graph archive.

```sh
for mode in on off; do
    OXE_ASM_KERNELS=$mode cargo test --locked -p kernels-sys --lib draft::tests
    OXE_ASM_KERNELS=$mode cargo test --locked -p qwen4exp --lib qsa_shared_scan
done
```

QEMU validates numerical behavior. Measure latency on Oryon with identical
model files, placement, cache state and draft widths before reporting a
speedup.
